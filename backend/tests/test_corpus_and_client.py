import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import savant_client  # noqa: E402
from app.corpus_builder import build_master_prefix, count_tokens  # noqa: E402


class FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(outcomes))


def _fake_response(content: str, reasoning: str | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, reasoning=reasoning)
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=80,
        prompt_tokens_details=SimpleNamespace(cached_tokens=64),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=usage, model="subq-savant-1.4"
    )


def _connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(
        request=httpx.Request("POST", "http://test.local/v1")
    )


def test_extract_json_plain() -> None:
    assert savant_client.extract_json('{"answer": "ok"}') == {"answer": "ok"}


def test_extract_json_fenced() -> None:
    text = '```json\n{"answer": "ok", "confidence": 0.5}\n```'
    assert savant_client.extract_json(text) == {"answer": "ok", "confidence": 0.5}


def test_extract_json_with_prose() -> None:
    text = 'Here is my answer:\n{"answer": "ok"}\nHope that helps.'
    assert savant_client.extract_json(text) == {"answer": "ok"}


def test_extract_json_invalid() -> None:
    assert savant_client.extract_json("no json here") is None
    assert savant_client.extract_json(None) is None


def test_query_savant_parses_response() -> None:
    client = FakeClient(
        [_fake_response('{"answer": "pong"}', reasoning="thought process")]
    )
    result = savant_client.query_savant("ping", client=client, sleep=lambda _: None)
    assert result["data"] == {"answer": "pong"}
    assert result["reasoning"] == "thought process"
    assert result["usage"] == {
        "prompt_tokens": 120,
        "cached_tokens": 64,
        "completion_tokens": 80,
        "reasoning_tokens": 30,
    }
    assert result["model"] == "subq-savant-1.4"


def test_query_savant_usage_missing_details() -> None:
    response = _fake_response('{"answer": "ok"}')
    response.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    result = savant_client.query_savant(
        "ping", client=FakeClient([response]), sleep=lambda _: None
    )
    assert result["usage"]["cached_tokens"] == 0
    assert result["usage"]["reasoning_tokens"] == 0
    assert result["reasoning"] is None


def test_query_savant_retries_transient_errors() -> None:
    client = FakeClient(
        [_connection_error(), _connection_error(), _fake_response('{"answer": "ok"}')]
    )
    delays: list[float] = []
    result = savant_client.query_savant(
        "ping", client=client, backoff_s=0.5, sleep=delays.append
    )
    assert result["data"] == {"answer": "ok"}
    assert client.chat.completions.calls == 3
    assert delays == [0.5, 1.0]


def test_query_savant_raises_after_max_attempts() -> None:
    client = FakeClient([_connection_error()])
    with pytest.raises(savant_client.SavantError):
        savant_client.query_savant("ping", client=client, sleep=lambda _: None)
    assert client.chat.completions.calls == 3


def test_api_key_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-subq-super-secret-key"
    monkeypatch.setattr(savant_client.settings, "subq_api_key", secret)
    response = httpx.Response(
        429, request=httpx.Request("POST", "http://test.local/v1")
    )
    rate_error = openai.RateLimitError(
        f"rate limited for key {secret}", response=response, body=None
    )
    with pytest.raises(savant_client.SavantError) as excinfo:
        savant_client.query_savant(
            "ping", client=FakeClient([rate_error]), sleep=lambda _: None
        )
    assert secret not in str(excinfo.value)
    assert "[redacted]" in str(excinfo.value)


def test_count_tokens_positive() -> None:
    assert count_tokens("hello world") > 0
    assert count_tokens("") == 0


def test_master_prefix_breakdown() -> None:
    result = build_master_prefix()
    assert result["total_tokens"] > 0
    assert set(result["breakdown"]) == {
        "system",
        "anatomy",
        "opsin_params",
        "simulator_sources",
        "papers",
    }
    assert result["breakdown"]["anatomy"] > 0
    assert result["breakdown"]["opsin_params"] > 0
    assert result["breakdown"]["simulator_sources"] > 0
    assert json.dumps(result["breakdown"])


@pytest.mark.skipif(
    os.getenv("SUBQ_LIVE") != "1" or not savant_client.settings.subq_api_key,
    reason="Set SUBQ_LIVE=1 and SUBQ_API_KEY to run the live SubQ connectivity test",
)
def test_live_subq_connectivity() -> None:
    result = savant_client.query_savant('Reply with JSON: {"answer": "pong"}')
    assert result["content"]
