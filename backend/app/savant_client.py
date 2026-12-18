from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.config import settings

DEFAULT_TIMEOUT_S = 180.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_S = 1.0

SYSTEM_PROMPT = """You are SubQ Savant, a computational neuroscientist specializing in optogenetics,
photon transport, opsin photocycles, cortical microcircuits and thermal safety.
Use the provided context (anatomy, opsin parameters, simulator sources, literature)
and answer the question with quantitative, cautious reasoning.

Respond with a single JSON object and no surrounding prose or markdown fences:
{
  "answer": string,
  "protocol": {
    "opsin": string | null,
    "wavelength_nm": number | null,
    "power_mw": number | null,
    "frequency_hz": number | null,
    "duty_cycle": number | null,
    "pulse_pattern": string | null,
    "target_cell_type": string | null
  },
  "rationale": string,
  "warnings": string[],
  "confidence": number
}"""


class SavantError(RuntimeError):
    pass


def _create_client() -> OpenAI:
    return OpenAI(
        base_url=settings.subq_base_url,
        api_key=settings.subq_api_key or "not-configured",
        timeout=DEFAULT_TIMEOUT_S,
        max_retries=0,
    )


def _sanitize(message: str) -> str:
    key = settings.subq_api_key
    if key and key in message:
        return message.replace(key, "[redacted]")
    return message


def extract_json(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    try:
        value = json.loads(candidate)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(candidate[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    cached = (
        getattr(prompt_details, "cached_tokens", 0)
        or getattr(usage, "prompt_cache_hit_tokens", 0)
        or getattr(usage, "cache_read_input_tokens", 0)
        or 0
    )
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "cached_tokens": int(cached),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(
            getattr(completion_details, "reasoning_tokens", 0) or 0
        ),
    }


def _usage_raw(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        try:
            payload = dump()
        except Exception:
            return {}
        if isinstance(payload, dict):
            return {str(key): value for key, value in payload.items()}
        return {}
    attributes = getattr(usage, "__dict__", None)
    if isinstance(attributes, dict):
        return {
            key: value for key, value in attributes.items() if not key.startswith("_")
        }
    return {}


TRANSIENT_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
)

_CACHE_KEY_SUPPORTED = True


def _create_completion(
    active_client: OpenAI,
    messages: list[ChatCompletionMessageParam],
    cache_key: str | None,
) -> Any:
    global _CACHE_KEY_SUPPORTED
    kwargs: dict[str, Any] = {
        "model": settings.model_id,
        "messages": messages,
        "reasoning_effort": "high",
    }
    if cache_key and _CACHE_KEY_SUPPORTED:
        try:
            return active_client.chat.completions.create(
                **kwargs, extra_body={"prompt_cache_key": cache_key}
            )
        except openai.BadRequestError:
            _CACHE_KEY_SUPPORTED = False
    return active_client.chat.completions.create(**kwargs)


def query_savant(
    prompt: str,
    *,
    context: str | None = None,
    system_prompt: str | None = None,
    client: OpenAI | None = None,
    cache_key: str | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    active_client = client or _create_client()
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
    ]
    if context:
        messages.append({"role": "user", "content": f"{context}\n\n{prompt}"})
    else:
        messages.append({"role": "user", "content": prompt})

    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            response = _create_completion(active_client, messages, cache_key)
        except TRANSIENT_ERRORS as error:
            last_error = error
            if attempt + 1 < max_attempts:
                sleep(backoff_s * (2**attempt))
            continue

        message = response.choices[0].message
        content = getattr(message, "content", None)
        reasoning = getattr(message, "reasoning", None)
        return {
            "content": content,
            "data": extract_json(content),
            "reasoning": reasoning,
            "usage": _usage(response),
            "usage_raw": _usage_raw(response),
            "model": getattr(response, "model", settings.model_id),
        }

    raise SavantError(
        _sanitize(f"SubQ request failed after {max_attempts} attempts: {last_error}")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the SubQ Savant API for a real connectivity check."
    )
    parser.add_argument(
        "--prompt", required=True, help="Question to send to the model."
    )
    parser.add_argument(
        "--context-file",
        type=Path,
        default=None,
        help="Optional UTF-8 file used as leading context.",
    )
    args = parser.parse_args()

    if not settings.subq_api_key:
        parser.error("SUBQ_API_KEY is not configured (add it to backend/.env)")

    context = (
        args.context_file.read_text(encoding="utf-8") if args.context_file else None
    )
    result = query_savant(args.prompt, context=context)
    summary = {
        "model": result["model"],
        "content": result["content"],
        "reasoning_present": result["reasoning"] is not None,
        "usage": result["usage"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
