import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.sandbox.cohort import evaluate_cohort
from app.sandbox.optics_heat import simulate_optics_heat
from app.sandbox.runner import BASELINE_PROTOCOL, run_baseline


def test_baseline_runs_deterministically() -> None:
    run_baseline.cache_clear()
    first = run_baseline()
    run_baseline.cache_clear()
    second = run_baseline()
    assert first["metrics"] == second["metrics"]


def test_thermal_rise_increases_with_laser_power() -> None:
    low = simulate_optics_heat(470, 5.0, fiber_radius_mm=1.5)
    high = simulate_optics_heat(470, 20.0, fiber_radius_mm=1.5)
    assert low.peak_delta_t_c > 0.0
    assert high.peak_delta_t_c > low.peak_delta_t_c


def test_red_light_penetrates_deeper_than_blue() -> None:
    blue = simulate_optics_heat(470, 50.0, fiber_radius_mm=1.5)
    red = simulate_optics_heat(635, 50.0, fiber_radius_mm=1.5)
    assert red.target_irradiance_mw_mm2 > blue.target_irradiance_mw_mm2


def test_composite_score_stays_in_bounds() -> None:
    metrics = run_baseline()["metrics"]
    assert 0.0 <= metrics["composite_score"] <= 100.0


def test_cohort_evaluation_stays_under_one_second() -> None:
    evaluate_cohort(BASELINE_PROTOCOL, 0.3143)
    started = time.perf_counter()
    report = evaluate_cohort(BASELINE_PROTOCOL, 0.3143)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert len(report["patients"]) == 5
    assert report["pass_rate"].endswith("/5")
    assert 0.0 <= report["min_fidelity"] <= 1.0
