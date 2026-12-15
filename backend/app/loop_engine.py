from __future__ import annotations

import asyncio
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

_SUPPORTED_WAVELENGTHS: tuple[int, ...] = tuple(
    sorted(int(value) for value in load_anatomy()["wavelengths_nm"])
)

_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SIM_LOCK = threading.Lock()

PROPOSAL_SYSTEM_PROMPT = """You are SubQ Savant operating inside OptoLoop, an autonomous
closed-loop optogenetics engine that iterates Hypothesis -> Simulation -> Evaluation.
Given the full uncompressed trace of previous attempts, propose the next protocol.

Respond with a single JSON object and no surrounding prose or markdown fences:
{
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

Rules:
- Optimize the 0-100 composite score while respecting human thermal safety.
- Supported wavelengths are 470, 590, 635 and 808 nm; other values are snapped.
- duty_cycle must be in [0.02, 0.9], power_mw in [1, 200], duration_ms in [150, 1000].
- Consider red-shifted opsins for depth, pulse patterns for desensitization,
  and off-target activation of non-target cell populations.
- Return only JSON."""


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
            original = float(raw.get(field))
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
            "visualization": _visualization(baseline),
        }

    def _build_prompt(self, iteration: int) -> str:
        return (
            f"Target goal: {self.target_goal}\n"
            f"Iteration {iteration} of {self.iterations}.\n"
            f"Baseline composite score: {self.baseline_score:.2f} "
            f"(iteration 0: {BASELINE_PROTOCOL['opsin']} at "
            f"{BASELINE_PROTOCOL['wavelength_nm']} nm, square wave).\n\n"
            "Uncompressed trace of all prior iterations (proposal JSON, simulation "
            "metrics, thermal/desensitization diagnostics, score delta vs baseline):\n"
            f"{json.dumps(self.trace, indent=2)}\n\n"
            "Propose the next protocol as strict JSON matching ProtocolProposal. "
            "In hypothesis_rationale, name the limitation you are addressing "
            "(depth attenuation, desensitization, thermal load, or off-target "
            "activation) and why your change should raise the composite score."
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

    async def _propose(
        self, iteration: int
    ) -> tuple[
        ProtocolProposal,
        dict[str, Any],
        list[str],
        str | None,
        str | None,
        dict[str, int],
        str,
        bool,
    ]:
        prompt = self._build_prompt(iteration)
        result = await asyncio.to_thread(
            self.savant_fn,
            prompt,
            context=self.master_prefix,
            system_prompt=PROPOSAL_SYSTEM_PROMPT,
        )
        usage = _normalize_usage(result.get("usage"))
        content = result.get("content")
        reasoning = result.get("reasoning")
        model = str(result.get("model") or settings.model_id)
        raw = result.get("data")

        proposal: ProtocolProposal | None = None
        clamped: list[str] = []
        error_message: str | None = None
        if raw is None:
            error_message = "response was not valid JSON"
        else:
            try:
                proposal, clamped = sanitize_proposal(raw)
            except ValidationError as error:
                error_message = f"schema validation failed: {error}"

        repair_used = False
        if proposal is None:
            repair_used = True
            repair = await asyncio.to_thread(
                self.savant_fn,
                self._build_repair_prompt(error_message, content),
                context=self.master_prefix,
                system_prompt=PROPOSAL_SYSTEM_PROMPT,
            )
            repair_usage = _normalize_usage(repair.get("usage"))
            usage = {key: usage[key] + repair_usage[key] for key in usage}
            raw = repair.get("data")
            if raw is not None:
                try:
                    proposal, clamped = sanitize_proposal(raw)
                except ValidationError:
                    proposal = None
            if proposal is None:
                raise LoopError(
                    f"Savant returned malformed JSON after one repair attempt ({error_message})"
                )
            content = repair.get("content")
            reasoning = repair.get("reasoning") or reasoning
            model = str(repair.get("model") or model)

        return (
            proposal,
            raw or {},
            clamped,
            content,
            reasoning,
            usage,
            model,
            repair_used,
        )

    def _simulate(self, protocol: dict[str, Any]) -> dict[str, Any]:
        with _SIM_LOCK:
            return self.evaluate_fn(protocol)

    async def _run_iteration(self, iteration: int) -> dict[str, Any]:
        record: dict[str, Any] = {
            "iteration": iteration,
            "timestamp": _now(),
            "status": "ok",
            "proposal": None,
            "raw_proposal": None,
            "clamped_fields": [],
            "metrics": None,
            "diagnostics": None,
            "score_delta_vs_baseline": None,
            "score_delta_vs_previous": None,
            "usage": _normalize_usage(None),
            "model": settings.model_id,
            "reasoning": None,
            "savant_content": None,
            "repair_used": False,
            "error": None,
            "visualization": None,
        }
        try:
            (
                proposal,
                raw,
                clamped,
                content,
                reasoning,
                usage,
                model,
                repair_used,
            ) = await self._propose(iteration)
        except Exception as error:
            record.update(status="error", error=f"{type(error).__name__}: {error}")
            return record

        record.update(
            {
                "proposal": proposal.model_dump(),
                "raw_proposal": raw,
                "clamped_fields": clamped,
                "usage": usage,
                "model": model,
                "reasoning": reasoning,
                "savant_content": content,
                "repair_used": repair_used,
            }
        )
        self._emit(
            "hypothesis_ready",
            {
                "iteration": iteration,
                "hypothesis_title": proposal.hypothesis_title,
                "hypothesis_rationale": proposal.hypothesis_rationale,
                "proposal": proposal.model_dump(),
                "clamped_fields": clamped,
            },
        )

        try:
            simulation = await asyncio.to_thread(self._simulate, proposal.to_protocol())
        except Exception as error:
            record.update(
                status="error",
                error=f"simulation failed: {type(error).__name__}: {error}",
            )
            return record

        metrics = simulation["metrics"]
        score = float(metrics["composite_score"])
        record.update(
            {
                "metrics": metrics,
                "diagnostics": _diagnostics(simulation),
                "score_delta_vs_baseline": round(score - self.baseline_score, 2),
                "score_delta_vs_previous": round(score - self.last_score, 2),
                "visualization": _visualization(simulation),
            }
        )
        self.last_score = score
        if score > self.best_score:
            self.best_score = score
            self.best_iteration = iteration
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
            if self.master_prefix is None:
                master = await asyncio.to_thread(build_master_prefix)
                self.master_prefix = master["prefix"]
                self.master_prefix_tokens = int(master["total_tokens"])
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
                self._emit("iteration_start", {"iteration": iteration})
                record = await self._run_iteration(iteration)
                self._save_iteration(iteration, record)
                self.iterations_completed = iteration
                self.trace.append(
                    {
                        "iteration": iteration,
                        "proposal": record.get("proposal"),
                        "metrics": record.get("metrics"),
                        "diagnostics": record.get("diagnostics"),
                        "score_delta_vs_baseline": record.get(
                            "score_delta_vs_baseline"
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
