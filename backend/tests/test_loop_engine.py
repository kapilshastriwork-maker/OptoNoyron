import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.loop_engine import LoopEngine, sanitize_proposal  # noqa: E402


def _usage() -> dict[str, int]:
    return {
        "prompt_tokens": 1000,
        "cached_tokens": 900,
        "completion_tokens": 50,
        "reasoning_tokens": 20,
    }


def _response(
    data: dict[str, Any] | None,
    content: str | None = None,
    reasoning: str | None = "reasoning trace",
    usage: dict[str, int] | None = None,
    model: str = "subq-savant-1.4",
) -> dict[str, Any]:
    return {
        "content": content if content is not None else json.dumps(data),
        "data": data,
        "reasoning": reasoning,
        "usage": usage or _usage(),
        "model": model,
    }


def _malformed() -> dict[str, Any]:
    return {
        "content": "this is not json",
        "data": None,
        "reasoning": None,
        "usage": _usage(),
        "model": "subq-savant-1.4",
    }


def _proposal(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "hypothesis_title": "Test hypothesis",
        "hypothesis_rationale": "Because it should improve the composite score",
        "target_cell_type": "pyramidal",
        "opsin": "ChR2",
        "wavelength_nm": 470,
        "power_mw": 50,
        "fiber_radius_mm": 1.5,
        "pulse_pattern": "square",
        "frequency_hz": 20,
        "duty_cycle": 0.2,
        "duration_ms": 500,
        "target_depth_mm": 12.65,
        "secondary_recovery_pulse": False,
    }
    base.update(overrides)
    return base


class FakeSavant:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        prompt: str,
        *,
        context: str | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append(
            {"prompt": prompt, "context": context, "system_prompt": system_prompt}
        )
        outcome = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if callable(outcome):
            outcome = outcome(self)
        return outcome


def test_loop_runs_baseline_and_two_iterations(tmp_path: Path) -> None:
    fake = FakeSavant(
        [
            _response(
                _proposal(
                    hypothesis_title="Clamp me",
                    power_mw=9999,
                    wavelength_nm=500,
                    duty_cycle=5.0,
                    duration_ms=5,
                    target_depth_mm=100,
                )
            ),
            _response(
                _proposal(
                    hypothesis_title="Red shift", opsin="ChrimsonR", wavelength_nm=590
                )
            ),
        ]
    )
    engine = LoopEngine(
        "testrun00001",
        iterations=2,
        target_goal="maximize score",
        runs_dir=tmp_path,
        savant_fn=fake,
    )
    asyncio.run(engine.run())

    run_dir = tmp_path / "testrun00001"
    for name in ("iter_00.json", "iter_01.json", "iter_02.json", "meta.json"):
        assert (run_dir / name).exists()

    baseline = json.loads((run_dir / "iter_00.json").read_text(encoding="utf-8"))
    assert baseline["iteration"] == 0
    assert baseline["score_delta_vs_baseline"] == 0.0
    assert 0.0 <= baseline["metrics"]["composite_score"] <= 100.0
    assert baseline["visualization"]["fluence"]["matrix_mw_mm2"]

    first = json.loads((run_dir / "iter_01.json").read_text(encoding="utf-8"))
    assert first["status"] == "ok"
    assert first["proposal"]["power_mw"] == 200.0
    assert first["proposal"]["wavelength_nm"] == 470.0
    assert first["proposal"]["duty_cycle"] == 0.9
    assert first["proposal"]["duration_ms"] == 150.0
    assert first["proposal"]["target_depth_mm"] == 19.0
    assert first["clamped_fields"]
    assert set(first["usage"]) == {
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "reasoning_tokens",
    }
    assert first["usage"]["prompt_tokens"] == 1000
    assert first["metrics"]["composite_score"] >= 0.0
    assert first["score_delta_vs_baseline"] == round(
        first["metrics"]["composite_score"] - baseline["metrics"]["composite_score"], 2
    )
    visualization = first["visualization"]
    assert visualization["fluence"]["matrix_mw_mm2"]
    assert visualization["depth_profile"]["fluence_mw_mm2"]
    assert visualization["light_mw_mm2"]
    assert visualization["photocurrent_pa"]
    assert "times_ms" in visualization["spike_raster"]

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["iterations_completed"] == 2


def test_master_prefix_is_byte_identical_across_calls(tmp_path: Path) -> None:
    fake = FakeSavant([_response(_proposal()), _response(_proposal())])
    engine = LoopEngine("prefixrun001", iterations=2, runs_dir=tmp_path, savant_fn=fake)
    asyncio.run(engine.run())

    contexts = [call["context"] for call in fake.calls]
    assert len(contexts) == 2
    assert contexts[0] is not None
    assert contexts[0].encode("utf-8") == contexts[1].encode("utf-8")


def test_malformed_json_triggers_one_repair(tmp_path: Path) -> None:
    fake = FakeSavant([_malformed(), _response(_proposal(hypothesis_title="Repaired"))])
    engine = LoopEngine("repairrun001", iterations=1, runs_dir=tmp_path, savant_fn=fake)
    asyncio.run(engine.run())

    record = json.loads(
        (tmp_path / "repairrun001" / "iter_01.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "ok"
    assert record["repair_used"] is True
    assert record["proposal"]["hypothesis_title"] == "Repaired"
    assert record["usage"]["prompt_tokens"] == 2000
    assert len(fake.calls) == 2
    assert fake.calls[0]["context"] == fake.calls[1]["context"]


def test_malformed_json_repair_failure_records_error_iteration(tmp_path: Path) -> None:
    fake = FakeSavant([_malformed(), _malformed()])
    engine = LoopEngine("failrun00001", iterations=1, runs_dir=tmp_path, savant_fn=fake)
    asyncio.run(engine.run())

    record = json.loads(
        (tmp_path / "failrun00001" / "iter_01.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "error"
    assert "malformed" in record["error"].lower()
    assert engine.status == "completed"
    meta = json.loads(
        (tmp_path / "failrun00001" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["status"] == "completed"
    assert any(event["event"] == "error" for event in engine.events)


def test_sse_events_are_emitted(tmp_path: Path) -> None:
    fake = FakeSavant([_response(_proposal())])
    engine = LoopEngine("sserun000001", iterations=1, runs_dir=tmp_path, savant_fn=fake)
    asyncio.run(engine.run())

    names = [event["event"] for event in engine.events]
    assert names[0] == "status"
    assert names[-1] == "run_complete"
    for required in (
        "iteration_start",
        "hypothesis_ready",
        "sim_complete",
        "run_complete",
    ):
        assert required in names
    sim_events = [event for event in engine.events if event["event"] == "sim_complete"]
    assert sim_events[-1]["data"]["visualization"]["fluence"]["matrix_mw_mm2"]


def test_protocol_proposal_clamps_unsafe_values() -> None:
    proposal, notes = sanitize_proposal(
        {
            "hypothesis_title": "Unsafe",
            "power_mw": 1e6,
            "wavelength_nm": 1200,
            "duty_cycle": 0.99,
            "duration_ms": 5,
            "frequency_hz": 10000,
            "fiber_radius_mm": 99,
            "target_depth_mm": 100,
            "opsin": "Unknown",
            "pulse_pattern": "weird",
            "target_cell_type": "motor",
        }
    )
    assert proposal.power_mw == 200.0
    assert proposal.wavelength_nm == 808.0
    assert proposal.duty_cycle == 0.9
    assert proposal.duration_ms == 150.0
    assert proposal.frequency_hz == 100.0
    assert proposal.fiber_radius_mm == 3.0
    assert proposal.target_depth_mm == 19.0
    assert proposal.opsin == "ChR2"
    assert proposal.pulse_pattern == "square"
    assert proposal.target_cell_type == "pyramidal"
    assert notes


def test_stop_event_halts_between_iterations(tmp_path: Path) -> None:
    def stop_after_first(_fake: FakeSavant) -> dict[str, Any]:
        engine.request_stop()
        return _response(_proposal())

    fake = FakeSavant([stop_after_first])
    engine = LoopEngine("stoprun00001", iterations=3, runs_dir=tmp_path, savant_fn=fake)
    asyncio.run(engine.run())

    assert engine.status == "stopped"
    assert (tmp_path / "stoprun00001" / "iter_01.json").exists()
    assert not (tmp_path / "stoprun00001" / "iter_02.json").exists()
    meta = json.loads(
        (tmp_path / "stoprun00001" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["stop_requested"] is True
    assert meta["status"] == "stopped"


def test_three_branch_promotion(tmp_path: Path) -> None:
    branches = {
        "branches": [
            _proposal(
                hypothesis_title="Branch A",
                power_mw=40,
                strategy="refine_best",
            ),
            _proposal(
                hypothesis_title="Branch B",
                opsin="ChrimsonR",
                wavelength_nm=590,
                pulse_pattern="dual_color_recovery",
                secondary_recovery_pulse=True,
                strategy="temporal_or_dual_color",
            ),
            _proposal(
                hypothesis_title="Branch C",
                opsin="ChRmine",
                wavelength_nm=635,
                power_mw=80,
                strategy="alt_opsin_or_beam",
            ),
        ]
    }
    fake = FakeSavant([_response(branches)])
    engine = LoopEngine(
        "branchrun001", iterations=1, runs_dir=tmp_path, savant_fn=fake
    )
    asyncio.run(engine.run())

    record = json.loads(
        (tmp_path / "branchrun001" / "iter_01.json").read_text(encoding="utf-8")
    )
    assert len(record["branches"]) == 3
    assert [branch["branch_id"] for branch in record["branches"]] == [
        "A",
        "B",
        "C",
    ]
    assert [branch["strategy"] for branch in record["branches"]] == [
        "refine_best",
        "temporal_or_dual_color",
        "alt_opsin_or_beam",
    ]
    scores = [branch["score"] for branch in record["branches"]]
    assert record["metrics"]["composite_score"] == max(scores)
    assert record["branch_id"] == record["branches"][scores.index(max(scores))][
        "branch_id"
    ]
    assert all(branch["post_mortem"] for branch in record["branches"])


def test_duplicate_branches_are_skipped(tmp_path: Path) -> None:
    same = _proposal()
    fake = FakeSavant(
        [_response({"branches": [same, dict(same), {**same, "power_mw": 70}]})]
    )
    engine = LoopEngine(
        "duprun000001", iterations=1, runs_dir=tmp_path, savant_fn=fake
    )
    asyncio.run(engine.run())

    record = json.loads(
        (tmp_path / "duprun000001" / "iter_01.json").read_text(encoding="utf-8")
    )
    statuses = [branch["status"] for branch in record["branches"]]
    assert statuses.count("duplicate") == 1
    assert statuses.count("ok") == 2


def test_post_mortem_and_prefix_hash_persisted(tmp_path: Path) -> None:
    fake = FakeSavant([_response(_proposal())])
    engine = LoopEngine(
        "hashrun00001", iterations=1, runs_dir=tmp_path, savant_fn=fake
    )
    asyncio.run(engine.run())

    record = json.loads(
        (tmp_path / "hashrun00001" / "iter_01.json").read_text(encoding="utf-8")
    )
    assert set(record["post_mortem"]) == {
        "optical",
        "thermal",
        "off_target",
        "desensitization",
    }
    assert record["post_mortem"]["optical"]["surface_fluence_mw_mm2"] > 0
    assert len(record["master_prefix_sha256"]) == 64
    meta = json.loads(
        (tmp_path / "hashrun00001" / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["master_prefix_sha256"] == record["master_prefix_sha256"]


def test_stagnation_detection() -> None:
    engine = LoopEngine(
        "stagnation01",
        iterations=1,
        runs_dir=Path("unused"),
        savant_fn=lambda *args, **kwargs: {},
    )
    engine.trace = [
        {
            "winner": {
                "metrics": {
                    "composite_score": 60.0,
                    "off_target_ratio": 0.5,
                    "desensitization_ratio": 0.3,
                }
            }
        },
        {
            "winner": {
                "metrics": {
                    "composite_score": 60.4,
                    "off_target_ratio": 0.5,
                    "desensitization_ratio": 0.3,
                }
            }
        },
    ]
    stagnant, details = engine._stagnation_state()
    assert stagnant is True
    assert details["score_gain"] == 0.4

    engine.trace = [
        {
            "winner": {
                "metrics": {
                    "composite_score": 50.0,
                    "off_target_ratio": 0.5,
                    "desensitization_ratio": 0.3,
                }
            }
        },
        {
            "winner": {
                "metrics": {
                    "composite_score": 55.0,
                    "off_target_ratio": 0.4,
                    "desensitization_ratio": 0.2,
                }
            }
        },
    ]
    stagnant, _ = engine._stagnation_state()
    assert stagnant is False


def test_anti_stagnation_prompt_appended() -> None:
    engine = LoopEngine(
        "promptrun0001",
        iterations=3,
        runs_dir=Path("unused"),
        savant_fn=lambda *args, **kwargs: {},
    )
    engine.baseline_score = 43.11
    engine.stagnation = True
    engine.stagnation_details = {"score_gain": 0.4}
    prompt = engine._build_prompt(2)
    assert "ANTI-STAGNATION MODE" in prompt
    assert prompt.index("ANTI-STAGNATION") > prompt.index("Uncompressed trace")

    engine.stagnation = False
    assert "ANTI-STAGNATION MODE" not in engine._build_prompt(2)


def test_robust_score_formula() -> None:
    from app.loop_engine import _robust_score

    assert (
        _robust_score(70.0, {"pass_fraction": 1.0, "worst_case_delta_t_c": 1.0})
        == 70.0
    )
    assert (
        _robust_score(70.0, {"pass_fraction": 0.0, "worst_case_delta_t_c": 2.0})
        == 23.0
    )
    assert (
        _robust_score(70.0, {"pass_fraction": 0.0, "worst_case_delta_t_c": 0.5})
        == 28.0
    )


def test_robustness_mode_recorded_in_meta(tmp_path: Path) -> None:
    fake = FakeSavant([_response(_proposal())])
    engine = LoopEngine(
        "robustrun001",
        iterations=1,
        runs_dir=tmp_path,
        savant_fn=fake,
        robustness_mode=True,
    )
    asyncio.run(engine.run())
    meta = json.loads(
        (tmp_path / "robustrun001" / "meta.json").read_text(encoding="utf-8")
    )
    record = json.loads(
        (tmp_path / "robustrun001" / "iter_01.json").read_text(encoding="utf-8")
    )
    assert meta["robustness_mode"] is True
    assert record["robust_score"] is not None

    engine.robustness_mode = True
    assert "ROBUSTNESS MODE" in engine._build_prompt(2)
