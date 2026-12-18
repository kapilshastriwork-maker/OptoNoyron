from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ValidationError, model_validator

from app.config import settings
from app.corpus_builder import build_master_prefix
from app.sandbox.anatomy import load_anatomy
from app.sandbox.runner import BASELINE_PROTOCOL, evaluate_protocol, run_baseline
from app.savant_client import query_savant

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"

DEFAULT_TARGET_GOAL = (
    "Maximize target spike fidelity while keeping thermal rise, off-target "
    "activation and opsin desensitization low."
)

CELL_TYPE_CHOICES = ("pyramidal", "pv", "sst")
OPSIN_CHOICES = ("ChR2", "ChrimsonR", "ChRmine", "GtACR2")
PATTERN_CHOICES = ("square", "ramp", "chirped_burst", "dual_color_recovery")
BRANCH_STRATEGIES = (
    "refine_best",
    "temporal_or_dual_color",
    "alt_opsin_or_beam",
)
MAX_BRANCHES = len(BRANCH_STRATEGIES)

_SUPPORTED_WAVELENGTHS: tuple[int, ...] = tuple(
    sorted(int(value) for value in load_anatomy()["wavelengths_nm"])
)

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SIM_LOCK = threading.Lock()

PROPOSAL_SYSTEM_PROMPT = """You are SubQ Savant operating inside OptoLoop, an autonomous
closed-loop optogenetics engine that iterates Hypothesis -> Simulation -> Evaluation.
Given the full uncompressed trace of previous attempts (winner and dead ends), propose
three genuinely distinct candidate protocols.

Respond with a single JSON object and no surrounding prose or markdown fences:
{
  "branches": [
    {
      "strategy": "refine_best" | "temporal_or_dual_color" | "alt_opsin_or_beam",
      "hypothesis_title": string,
      "hypothesis_rationale": string,
      "target_cell_type": "pyramidal" | "pv" | "sst",
      "target_depth_mm": number,
      "opsin": "ChR2" | "ChrimsonR" | "ChRmine" | "GtACR2",
      "wavelength_nm": number,
      "power_mw": number,
      "fiber_radius_mm": number,
      "pulse_pattern": "square" | "ramp" | "chirped_burst" | "dual_color_recovery",
      "frequency_hz": number,
      "duty_cycle": number,
      "duration_ms": number,
      "secondary_recovery_pulse": boolean | number
    }
  ]
}

Rules:
- Exactly 3 branches: A = refine_best, B = temporal_or_dual_color, C = alt_opsin_or_beam.
- Optimize the 0-100 composite score while respecting human thermal safety.
- Supported wavelengths are 470, 590, 635 and 808 nm; other values are snapped.
- duty_cycle in [0.02, 0.9], power_mw in [1, 200], duration_ms in [150, 1000].
- Use the post-mortem diagnostics: optical depth losses, thermal hotspot location,
  off-target attribution and desensitization.
- Return only JSON."""

ANTI_STAGNATION_PROMPT = """ANTI-STAGNATION MODE (score gain over the last 2 iterations: {gain:+.2f} points):
- Minor tweaks are forbidden: do NOT change duration_ms, fiber_radius_mm, duty_cycle or
  power_mw by less than 10% unless the branch also changes a mechanism (opsin,
  wavelength, pulse_pattern, target_cell_type or secondary_recovery_pulse).
- Each branch must test a different unexplored mechanism and must name it in
  hypothesis_rationale.
- Attack the dominant cause reported in the latest post-mortem (rebound vs PV/SST
  recruitment, thermal hotspot layer, desensitization) instead of re-tuning the same
  protocol."""


class LoopError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_choice(value: Any, choices: tuple[str, ...], default: str) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        for choice in choices:
            if normalized == choice.lower():
                return choice
    return default


def _coerce_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


def _snap_wavelength(value: float) -> float:
    return float(
        min(_SUPPORTED_WAVELENGTHS, key=lambda wavelength: abs(wavelength - value))
    )


class ProtocolProposal(BaseModel):
    hypothesis_title: str = "Untitled hypothesis"
    hypothesis_rationale: str = ""
    target_cell_type: Literal["pyramidal", "pv", "sst"] = "pyramidal"
    target_depth_mm: float = 12.65
    opsin: Literal["ChR2", "ChrimsonR", "ChRmine", "GtACR2"] = "ChR2"
    wavelength_nm: float = 470.0
    power_mw: float = 50.0
    fiber_radius_mm: float = 1.5
    pulse_pattern: Literal["square", "ramp", "chirped_burst", "dual_color_recovery"] = (
        "square"
    )
    frequency_hz: float = 20.0
    duty_cycle: float = 0.2
    duration_ms: float = 500.0
    secondary_recovery_pulse: bool | float = False

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        values = dict(values)
        values["target_cell_type"] = _coerce_choice(
            values.get("target_cell_type"), CELL_TYPE_CHOICES, "pyramidal"
        )
        values["opsin"] = _coerce_choice(values.get("opsin"), OPSIN_CHOICES, "ChR2")
        values["pulse_pattern"] = _coerce_choice(
            values.get("pulse_pattern"), PATTERN_CHOICES, "square"
        )
        defaults = {
            "target_depth_mm": 12.65,
            "wavelength_nm": 470.0,
            "power_mw": 50.0,
            "fiber_radius_mm": 1.5,
            "frequency_hz": 20.0,
            "duty_cycle": 0.2,
            "duration_ms": 500.0,
        }
        for field, default in defaults.items():
            values[field] = _coerce_float(values.get(field), default)
        title = values.get("hypothesis_title")
        values["hypothesis_title"] = (
            str(title).strip() if title else "Untitled hypothesis"
        )
        rationale = values.get("hypothesis_rationale")
        values["hypothesis_rationale"] = str(rationale) if rationale else ""
        secondary = values.get("secondary_recovery_pulse", False)
        if not isinstance(secondary, bool):
            try:
                secondary = float(secondary)
            except (TypeError, ValueError):
                secondary = 0.0
            secondary = min(max(secondary, 0.0), 5.0)
        values["secondary_recovery_pulse"] = secondary
        return values

    @model_validator(mode="after")
    def _clamp(self) -> "ProtocolProposal":
        wavelength = min(max(self.wavelength_nm, 400.0), 900.0)
        self.wavelength_nm = _snap_wavelength(wavelength)
        self.power_mw = min(max(self.power_mw, 1.0), 200.0)
        self.duty_cycle = min(max(self.duty_cycle, 0.02), 0.9)
        self.duration_ms = min(max(self.duration_ms, 150.0), 1000.0)
        self.frequency_hz = min(max(self.frequency_hz, 0.5), 100.0)
        self.fiber_radius_mm = min(max(self.fiber_radius_mm, 0.05), 3.0)
        self.target_depth_mm = min(max(self.target_depth_mm, 1.0), 19.0)
        return self

    def to_protocol(self) -> dict[str, Any]:
        return {
            "opsin": self.opsin,
            "wavelength_nm": int(round(self.wavelength_nm)),
            "power_mw": self.power_mw,
            "frequency_hz": self.frequency_hz,
            "duty_cycle": self.duty_cycle,
            "pulse_pattern": self.pulse_pattern,
            "target_cell_type": self.target_cell_type,
            "target_depth_mm": self.target_depth_mm,
            "fiber_radius_mm": self.fiber_radius_mm,
            "secondary_recovery_pulse": self.secondary_recovery_pulse,
            "duration_ms": self.duration_ms,
        }


class BranchProposal(ProtocolProposal):
    strategy: str = "refine_best"


def sanitize_proposal(raw: dict[str, Any]) -> tuple[ProtocolProposal, list[str]]:
    proposal = ProtocolProposal.model_validate(raw)
    notes: list[str] = []
    for field in (
        "wavelength_nm",
        "power_mw",
        "duty_cycle",
        "duration_ms",
        "frequency_hz",
        "fiber_radius_mm",
        "target_depth_mm",
    ):
        try:
            original = float(str(raw.get(field)))
        except (TypeError, ValueError):
            continue
        final = float(getattr(proposal, field))
        if abs(original - final) > 1e-9:
            notes.append(f"{field}: {original:g} -> {final:g}")
    for field, choices in (
        ("opsin", OPSIN_CHOICES),
        ("target_cell_type", CELL_TYPE_CHOICES),
        ("pulse_pattern", PATTERN_CHOICES),
    ):
        original = raw.get(field)
        if original is not None and str(original) != str(getattr(proposal, field)):
            notes.append(f"{field}: {original!r} -> {getattr(proposal, field)}")
    return proposal, notes


def parse_branches(data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    raw = data.get("branches")
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if any(
        key in data
        for key in (
            "opsin",
            "wavelength_nm",
            "power_mw",
            "pulse_pattern",
            "target_cell_type",
        )
    ):
        return [data]
    return []


def sanitize_branch(
    raw: dict[str, Any], index: int
) -> tuple[BranchProposal, list[str]]:
    proposal, notes = sanitize_proposal(raw)
    strategy = str(raw.get("strategy") or raw.get("role") or "").strip().lower()
    if strategy not in BRANCH_STRATEGIES:
        strategy = BRANCH_STRATEGIES[min(index, MAX_BRANCHES - 1)]
    branch = BranchProposal(**proposal.model_dump(), strategy=strategy)
    return branch, notes


def _robust_score(score: float, cohort: dict[str, Any]) -> float:
    pass_fraction = float(cohort.get("pass_fraction", 0.0) or 0.0)
    worst_delta_t = float(cohort.get("worst_case_delta_t_c", 0.0) or 0.0)
    adjusted = score * (0.4 + 0.6 * pass_fraction)
    penalty = min(5.0, max(0.0, worst_delta_t - 1.0) * 5.0)
    return round(max(0.0, adjusted - penalty), 2)


def _normalize_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "cached_tokens": int(usage.get("cached_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "reasoning_tokens": int(usage.get("reasoning_tokens", 0) or 0),
    }


def _diagnostics(simulation: dict[str, Any]) -> dict[str, Any]:
    metrics = simulation["metrics"]
    target = simulation["target"]
    return {
        "target_cell_type": target["cell_type"],
        "target_depth_mm": target["depth_mm"],
        "target_irradiance_mw_mm2": target["irradiance_mw_mm2"],
        "target_fidelity": metrics["target_fidelity"],
        "peak_delta_t_c": metrics["peak_delta_t_c"],
        "desensitization_ratio": metrics["desensitization_ratio"],
        "off_target_ratio": metrics["off_target_ratio"],
    }


def _visualization(simulation: dict[str, Any]) -> dict[str, Any]:
    series = simulation["series"]
    return {
        "time_ms": series["time_ms"],
        "light_mw_mm2": series["light_mw_mm2"],
        "recovery_light_mw_mm2": series["recovery_light_mw_mm2"],
        "photocurrent_pa": series["photocurrent_pa"],
        "membrane_mv": series["membrane_mv"],
        "spike_raster": series["spike_raster"],
        "fluence": simulation["fluence"],
        "depth_profile": simulation["depth_profile"],
    }


class LoopEngine:
    def __init__(
        self,
        run_id: str,
        iterations: int,
        target_goal: str = DEFAULT_TARGET_GOAL,
        *,
        runs_dir: Path | str = RUNS_DIR,
        savant_fn: Callable[..., dict[str, Any]] = query_savant,
        evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]] = evaluate_protocol,
        baseline_fn: Callable[[], dict[str, Any]] = run_baseline,
        master_prefix: str | None = None,
        robustness_mode: bool = False,
    ) -> None:
        self.run_id = run_id
        self.iterations = max(1, int(iterations))
        self.target_goal = target_goal
        self.runs_dir = Path(runs_dir)
        self.run_dir = self.runs_dir / run_id
        self.savant_fn = savant_fn
        self.evaluate_fn = evaluate_fn
        self.baseline_fn = baseline_fn
        self.master_prefix = master_prefix
        self.master_prefix_tokens = 0
        self.master_prefix_sha256: str | None = None
        self.robustness_mode = robustness_mode
        self.stagnation = False
        self.stagnation_details: dict[str, Any] = {}
        self.best_protocol: dict[str, Any] | None = None

        self.events: list[dict[str, Any]] = []
        self.stop_event = threading.Event()
        self.status = "pending"
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.finished = False
        self.error: str | None = None

        self.baseline_score = 0.0
        self.best_score = 0.0
        self.best_iteration = 0
        self.last_score = 0.0
        self.iterations_completed = 0
        self.trace: list[dict[str, Any]] = []
        self.task: asyncio.Task[None] | None = None

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        self.events.append({"event": event, "data": data, "timestamp": _now()})

    def request_stop(self) -> None:
        self.stop_event.set()

    def _write_meta(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": self.run_id,
            "target_goal": self.target_goal,
            "iterations_requested": self.iterations,
            "iterations_completed": self.iterations_completed,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": _now(),
            "finished_at": self.finished_at,
            "model": settings.model_id,
            "master_prefix_tokens": self.master_prefix_tokens,
            "master_prefix_sha256": self.master_prefix_sha256,
            "robustness_mode": self.robustness_mode,
            "baseline_score": round(self.baseline_score, 2),
            "best_score": round(self.best_score, 2),
            "best_iteration": self.best_iteration,
            "stop_requested": self.stop_event.is_set(),
            "error": self.error,
        }
        (self.run_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

    def _save_iteration(self, iteration: int, record: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / f"iter_{iteration:02d}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        self._write_meta()

    def _baseline_record(self, baseline: dict[str, Any]) -> dict[str, Any]:
        return {
            "iteration": 0,
            "timestamp": _now(),
            "status": "ok",
            "proposal": {
                **BASELINE_PROTOCOL,
                "hypothesis_title": "Baseline textbook protocol",
                "hypothesis_rationale": (
                    "470 nm, 20 Hz square-wave ChR2 stimulation with the default "
                    "wide transcranial beam."
                ),
            },
            "raw_proposal": dict(BASELINE_PROTOCOL),
            "clamped_fields": [],
            "metrics": baseline["metrics"],
            "diagnostics": _diagnostics(baseline),
            "score_delta_vs_baseline": 0.0,
            "score_delta_vs_previous": 0.0,
            "usage": _normalize_usage(None),
            "model": settings.model_id,
            "reasoning": None,
            "savant_content": None,
            "repair_used": False,
            "error": None,
            "post_mortem": baseline.get("post_mortem"),
            "branches": [],
            "branch_id": None,
            "branch_strategy": "baseline",
            "usage_raw": {},
            "master_prefix_sha256": self.master_prefix_sha256,
            "stagnation": False,
            "anti_stagnation_violation": False,
            "visualization": _visualization(baseline),
        }

    def _build_prompt(self, iteration: int) -> str:
        stagnation_block = ""
        if self.stagnation:
            stagnation_block = "\n\n" + ANTI_STAGNATION_PROMPT.format(
                gain=float(self.stagnation_details.get("score_gain", 0.0))
            )
        robustness_block = ""
        if self.robustness_mode:
            robustness_block = (
                "\n\nROBUSTNESS MODE: optimize the worst-case virtual patient rather "
                "than the reference head. Prefer protocols with a high cohort pass "
                "rate, worst-case ΔT within +1.0 °C and minimum cohort fidelity above "
                "0.65. Branches are ranked by composite × (0.4 + 0.6 × pass_fraction) "
                "with an extra penalty when worst-case ΔT exceeds +1.0 °C."
            )
        return (
            f"Target goal: {self.target_goal}\n"
            f"Baseline composite score: {self.baseline_score:.2f} "
            f"(iteration 0: {BASELINE_PROTOCOL['opsin']} at "
            f"{BASELINE_PROTOCOL['wavelength_nm']} nm, square wave).\n"
            f"Best score so far: {self.best_score:.2f} "
            f"(iteration {self.best_iteration}).\n"
            f"Iteration {iteration} of {self.iterations}.\n\n"
            "Uncompressed trace of all prior iterations (winner and dead-end branches, "
            "simulation metrics, post-mortem diagnostics, score deltas):\n"
            f"{json.dumps(self.trace, indent=2)}"
            f"{stagnation_block}{robustness_block}\n\n"
            f"Return strict JSON with exactly {MAX_BRANCHES} branches:\n"
            '{"branches": [BranchProposal, BranchProposal, BranchProposal]}\n'
            "Each BranchProposal contains every ProtocolProposal field plus a "
            f"`strategy` from {list(BRANCH_STRATEGIES)}. Commit branch A to "
            "refine_best, branch B to temporal_or_dual_color and branch C to "
            "alt_opsin_or_beam. Name the limitation each branch addresses in "
            "hypothesis_rationale."
        )

    @staticmethod
    def _build_repair_prompt(
        error_message: str | None, previous_content: str | None
    ) -> str:
        return (
            f"Your previous response could not be used: {error_message}.\n\n"
            f"Previous response:\n{previous_content or '<empty>'}\n\n"
            "Return ONLY a valid JSON object matching the ProtocolProposal schema. "
            "No prose, no markdown fences."
        )

    def _parse_branch_data(self, data: dict[str, Any] | None) -> list[dict[str, Any]]:
        branches: list[dict[str, Any]] = []
        for index, raw in enumerate(parse_branches(data)[:MAX_BRANCHES]):
            try:
                branch, clamped = sanitize_branch(raw, index)
            except ValidationError:
                continue
            branches.append({"branch": branch, "raw": raw, "clamped": clamped})
        return branches

    async def _propose(
        self, iteration: int
    ) -> tuple[
        list[dict[str, Any]],
        str | None,
        str | None,
        dict[str, int],
        dict[str, Any],
        str,
        bool,
    ]:
        prompt = self._build_prompt(iteration)
        result = await asyncio.to_thread(
            self.savant_fn,
            prompt,
            context=self.master_prefix,
            system_prompt=PROPOSAL_SYSTEM_PROMPT,
            cache_key=self.run_id,
        )
        usage = _normalize_usage(result.get("usage"))
        usage_raw: dict[str, Any] = {"main": result.get("usage_raw") or {}}
        content = result.get("content")
        reasoning = result.get("reasoning")
        model = str(result.get("model") or settings.model_id)
        branches = self._parse_branch_data(result.get("data"))

        repair_used = False
        if not branches:
            repair_used = True
            repair = await asyncio.to_thread(
                self.savant_fn,
                self._build_repair_prompt(
                    'response was not a usable BranchSet (expected {"branches": [...]})',
                    content,
                ),
                context=self.master_prefix,
                system_prompt=PROPOSAL_SYSTEM_PROMPT,
                cache_key=self.run_id,
            )
            repair_usage = _normalize_usage(repair.get("usage"))
            usage = {key: usage[key] + repair_usage[key] for key in usage}
            usage_raw["repair"] = repair.get("usage_raw") or {}
            branches = self._parse_branch_data(repair.get("data"))
            if not branches:
                raise LoopError(
                    "Savant returned malformed JSON after one repair attempt"
                )
            content = repair.get("content")
            reasoning = repair.get("reasoning") or reasoning
            model = str(repair.get("model") or model)

        return branches, content, reasoning, usage, usage_raw, model, repair_used

    def _simulate(self, protocol: dict[str, Any]) -> dict[str, Any]:
        with _SIM_LOCK:
            return self.evaluate_fn(protocol)

    def _stagnation_state(self) -> tuple[bool, dict[str, Any]]:
        history = [
            entry["winner"]["metrics"]
            for entry in self.trace
            if entry.get("winner", {}).get("metrics")
        ]
        if len(history) < 2:
            return False, {}
        latest, previous = history[-1], history[-2]
        gain = float(latest["composite_score"]) - float(previous["composite_score"])
        off_delta = float(latest["off_target_ratio"]) - float(
            previous["off_target_ratio"]
        )
        des_delta = float(latest["desensitization_ratio"]) - float(
            previous["desensitization_ratio"]
        )
        stagnant = gain < 1.0 or (gain < 3.0 and off_delta >= 0 and des_delta >= 0)
        return stagnant, {
            "score_gain": round(gain, 2),
            "off_target_delta": round(off_delta, 3),
            "desensitization_delta": round(des_delta, 3),
        }

    def _anti_stagnation_violation(self, branches: list[dict[str, Any]]) -> bool:
        if not self.stagnation or not branches:
            return False
        best = self.best_protocol or BASELINE_PROTOCOL
        for entry in branches:
            protocol = entry["branch"].to_protocol()
            if (
                protocol["opsin"] != best.get("opsin")
                or int(protocol["wavelength_nm"]) != int(best.get("wavelength_nm", 470))
                or protocol["pulse_pattern"] != best.get("pulse_pattern")
                or protocol["target_cell_type"] != best.get("target_cell_type")
            ):
                return False
            for field in (
                "duration_ms",
                "fiber_radius_mm",
                "duty_cycle",
                "power_mw",
            ):
                reference = abs(float(best.get(field, protocol[field]))) or 1.0
                change = abs(
                    float(protocol[field]) - float(best.get(field, protocol[field]))
                )
                if change / reference >= 0.1:
                    return False
        return True

    async def _run_iteration(self, iteration: int) -> dict[str, Any]:
        record: dict[str, Any] = {
            "iteration": iteration,
            "timestamp": _now(),
            "status": "ok",
            "proposal": None,
            "raw_proposal": None,
            "clamped_fields": [],
            "metrics": None,
            "post_mortem": None,
            "diagnostics": None,
            "score_delta_vs_baseline": None,
            "score_delta_vs_previous": None,
            "usage": _normalize_usage(None),
            "usage_raw": {},
            "model": settings.model_id,
            "reasoning": None,
            "savant_content": None,
            "repair_used": False,
            "error": None,
            "visualization": None,
            "branches": [],
            "branch_id": None,
            "branch_strategy": None,
            "robust_score": None,
            "master_prefix_sha256": self.master_prefix_sha256,
            "stagnation": self.stagnation,
            "anti_stagnation_violation": False,
        }
        try:
            (
                branches,
                content,
                reasoning,
                usage,
                usage_raw,
                model,
                repair_used,
            ) = await self._propose(iteration)
        except Exception as error:
            record.update(status="error", error=f"{type(error).__name__}: {error}")
            return record

        record.update(
            {
                "usage": usage,
                "usage_raw": usage_raw,
                "model": model,
                "reasoning": reasoning,
                "savant_content": content,
                "repair_used": repair_used,
            }
        )
        first = branches[0]
        self._emit(
            "hypothesis_ready",
            {
                "iteration": iteration,
                "branch_count": len(branches),
                "strategies": [entry["branch"].strategy for entry in branches],
                "hypothesis_title": first["branch"].hypothesis_title,
                "hypothesis_rationale": first["branch"].hypothesis_rationale,
                "proposal": first["branch"].model_dump(),
                "clamped_fields": first["clamped"],
            },
        )

        evaluated: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for index, entry in enumerate(branches):
            branch: BranchProposal = entry["branch"]
            protocol = branch.to_protocol()
            signature = tuple(sorted(protocol.items()))
            result: dict[str, Any] = {
                "branch_id": chr(ord("A") + index),
                "strategy": branch.strategy,
                "proposal": branch.model_dump(),
                "raw_proposal": entry["raw"],
                "clamped_fields": entry["clamped"],
                "status": "ok",
                "metrics": None,
                "post_mortem": None,
                "score": None,
                "error": None,
                "visualization": None,
            }
            if signature in seen:
                result["status"] = "duplicate"
                evaluated.append(result)
                continue
            seen.add(signature)
            try:
                simulation = await asyncio.to_thread(self._simulate, protocol)
            except Exception as error:
                result.update(
                    status="error",
                    error=f"{type(error).__name__}: {error}",
                )
                evaluated.append(result)
                continue
            result.update(
                {
                    "metrics": simulation["metrics"],
                    "post_mortem": simulation.get("post_mortem"),
                    "score": float(simulation["metrics"]["composite_score"]),
                    "visualization": simulation,
                }
            )
            if self.robustness_mode:
                result["robust_score"] = _robust_score(
                    float(result["score"]),
                    simulation.get("cohort") or {},
                )
            evaluated.append(result)

        record["branches"] = [
            {
                key: entry.get(key)
                for key in (
                    "branch_id",
                    "strategy",
                    "status",
                    "proposal",
                    "clamped_fields",
                    "metrics",
                    "post_mortem",
                    "score",
                    "robust_score",
                    "error",
                )
            }
            for entry in evaluated
        ]
        record["anti_stagnation_violation"] = self._anti_stagnation_violation(branches)

        successful = [entry for entry in evaluated if entry["status"] == "ok"]
        if not successful:
            record.update(status="error", error="all branches failed")
            return record

        winner = max(
            successful,
            key=lambda entry: float(entry.get("robust_score", entry["score"])),
        )
        metrics = winner["metrics"]
        score = float(winner["score"])
        record.update(
            {
                "proposal": winner["proposal"],
                "raw_proposal": winner["raw_proposal"],
                "clamped_fields": winner["clamped_fields"],
                "metrics": metrics,
                "post_mortem": winner["post_mortem"],
                "diagnostics": _diagnostics(winner["visualization"]),
                "branch_id": winner["branch_id"],
                "branch_strategy": winner["strategy"],
                "score_delta_vs_baseline": round(score - self.baseline_score, 2),
                "score_delta_vs_previous": round(score - self.last_score, 2),
                "robust_score": winner.get("robust_score"),
                "visualization": _visualization(winner["visualization"]),
            }
        )
        self.last_score = score
        if score > self.best_score:
            self.best_score = score
            self.best_iteration = iteration
            self.best_protocol = winner["proposal"]
        return record

    async def run(self) -> None:
        self.status = "running"
        self.started_at = _now()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._write_meta()
        self._emit(
            "status",
            {
                "run_id": self.run_id,
                "status": "running",
                "iterations": self.iterations,
                "target_goal": self.target_goal,
            },
        )
        try:
            prefix = self.master_prefix
            if prefix is None:
                master = await asyncio.to_thread(build_master_prefix)
                prefix = master["prefix"]
                self.master_prefix = prefix
                self.master_prefix_tokens = int(master["total_tokens"])
            self.master_prefix_sha256 = hashlib.sha256(
                prefix.encode("utf-8")
            ).hexdigest()
            self._write_meta()

            self._emit("iteration_start", {"iteration": 0, "kind": "baseline"})
            baseline = await asyncio.to_thread(self.baseline_fn)
            self.baseline_score = float(baseline["metrics"]["composite_score"])
            self.best_score = self.baseline_score
            self.best_iteration = 0
            self.last_score = self.baseline_score
            baseline_record = self._baseline_record(baseline)
            self._save_iteration(0, baseline_record)
            self._emit(
                "sim_complete",
                {
                    "iteration": 0,
                    "metrics": baseline["metrics"],
                    "score_delta_vs_baseline": 0.0,
                    "visualization": baseline_record["visualization"],
                },
            )

            for iteration in range(1, self.iterations + 1):
                if self.stop_event.is_set():
                    self.status = "stopped"
                    break
                self.stagnation, self.stagnation_details = self._stagnation_state()
                self._emit("iteration_start", {"iteration": iteration})
                record = await self._run_iteration(iteration)
                self._save_iteration(iteration, record)
                self.iterations_completed = iteration
                self.trace.append(
                    {
                        "iteration": iteration,
                        "winner": {
                            "branch_id": record.get("branch_id"),
                            "strategy": record.get("branch_strategy"),
                            "proposal": record.get("proposal"),
                            "metrics": record.get("metrics"),
                            "post_mortem": record.get("post_mortem"),
                            "score_delta_vs_baseline": record.get(
                                "score_delta_vs_baseline"
                            ),
                            "robust_score": record.get("robust_score"),
                        },
                        "branches": [
                            {
                                key: branch.get(key)
                                for key in (
                                    "branch_id",
                                    "strategy",
                                    "status",
                                    "proposal",
                                    "metrics",
                                    "post_mortem",
                                    "score",
                                    "error",
                                )
                            }
                            for branch in record.get("branches", [])
                        ],
                        "stagnation": record.get("stagnation"),
                        "anti_stagnation_violation": record.get(
                            "anti_stagnation_violation"
                        ),
                        "error": record.get("error"),
                    }
                )
                if record["status"] == "error":
                    self._emit(
                        "error",
                        {
                            "iteration": iteration,
                            "message": record.get("error") or "unknown error",
                        },
                    )
                else:
                    self._emit(
                        "sim_complete",
                        {
                            "iteration": iteration,
                            "metrics": record["metrics"],
                            "score_delta_vs_baseline": record[
                                "score_delta_vs_baseline"
                            ],
                            "visualization": record["visualization"],
                        },
                    )

            if self.status == "running":
                self.status = "stopped" if self.stop_event.is_set() else "completed"
        except Exception as error:
            self.status = "error"
            self.error = f"{type(error).__name__}: {error}"
            self._emit("error", {"iteration": None, "message": self.error})
        finally:
            self.finished_at = _now()
            self._write_meta()
            self._emit(
                "run_complete",
                {
                    "run_id": self.run_id,
                    "status": self.status,
                    "iterations_completed": self.iterations_completed,
                    "baseline_score": round(self.baseline_score, 2),
                    "best_score": round(self.best_score, 2),
                    "best_iteration": self.best_iteration,
                    "error": self.error,
                },
            )
            self.finished = True


_ACTIVE_RUNS: dict[str, LoopEngine] = {}


def ensure_runs_dir(runs_dir: Path | str = RUNS_DIR) -> Path:
    directory = Path(runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def create_run(
    iterations: int = 10,
    target_goal: str = DEFAULT_TARGET_GOAL,
    **kwargs: Any,
) -> LoopEngine:
    ensure_runs_dir(kwargs.get("runs_dir", RUNS_DIR))
    run_id = uuid.uuid4().hex[:12]
    engine = LoopEngine(run_id, iterations, target_goal, **kwargs)
    _ACTIVE_RUNS[run_id] = engine
    return engine


async def start_run(
    iterations: int = 10, target_goal: str = DEFAULT_TARGET_GOAL, **kwargs: Any
) -> str:
    engine = create_run(iterations, target_goal, **kwargs)
    engine.task = asyncio.create_task(engine.run())
    return engine.run_id


def request_stop(run_id: str) -> bool:
    engine = _ACTIVE_RUNS.get(run_id)
    if engine is None:
        return False
    engine.request_stop()
    return True


def get_run(run_id: str) -> LoopEngine | None:
    return _ACTIVE_RUNS.get(run_id)


def _run_path(run_id: str, runs_dir: Path) -> Path | None:
    if not _RUN_ID_PATTERN.match(run_id):
        return None
    return runs_dir / run_id


def list_runs(runs_dir: Path | str = RUNS_DIR) -> list[dict[str, Any]]:
    directory = Path(runs_dir)
    if not directory.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for run_dir in directory.iterdir():
        meta_path = run_dir / "meta.json"
        if not run_dir.is_dir() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summaries.append(
            {
                key: meta.get(key)
                for key in (
                    "run_id",
                    "status",
                    "target_goal",
                    "iterations_requested",
                    "iterations_completed",
                    "baseline_score",
                    "best_score",
                    "best_iteration",
                    "started_at",
                    "finished_at",
                )
            }
        )
    return sorted(
        summaries, key=lambda item: item.get("started_at") or "", reverse=True
    )


def read_run(run_id: str, runs_dir: Path | str = RUNS_DIR) -> dict[str, Any] | None:
    path = _run_path(run_id, Path(runs_dir))
    if path is None:
        return None
    meta_path = path / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    iterations: list[dict[str, Any]] = []
    for iteration_path in sorted(path.glob("iter_*.json")):
        try:
            iterations.append(json.loads(iteration_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return {"meta": meta, "iterations": iterations}
