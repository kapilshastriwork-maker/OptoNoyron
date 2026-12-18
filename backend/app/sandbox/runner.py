from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from app.sandbox.anatomy import (
    CELL_TYPES,
    available_opsins,
    cell_counts,
    layer_indices,
    layer_stack,
    opsin_spec,
)
from app.sandbox.cohort import evaluate_cohort
from app.sandbox.circuit import run_circuit
from app.sandbox.opsin import (
    LIGHT_ONSET_MS,
    PULSE_PATTERNS,
    build_light_waveform,
    simulate_photocycle,
)
from app.sandbox.optics_heat import simulate_optics_heat

PROTOCOL_DEFAULTS: dict[str, Any] = {
    "opsin": "ChR2",
    "wavelength_nm": 470,
    "power_mw": 50.0,
    "frequency_hz": 20.0,
    "duty_cycle": 0.2,
    "pulse_pattern": "square",
    "target_cell_type": "pyramidal",
    "target_depth_mm": 12.65,
    "fiber_radius_mm": 1.5,
    "secondary_recovery_pulse": False,
    "duration_ms": 500.0,
}

BASELINE_PROTOCOL: dict[str, Any] = dict(PROTOCOL_DEFAULTS)

MAX_SERIES_POINTS = 101
RASTER_LIMIT = 3000


def _validate(protocol: dict[str, Any]) -> None:
    if protocol["opsin"] not in available_opsins():
        raise ValueError(f"Unknown opsin '{protocol['opsin']}'")
    if protocol["pulse_pattern"] not in PULSE_PATTERNS:
        raise ValueError(f"pulse_pattern must be one of {PULSE_PATTERNS}")
    if protocol["target_cell_type"] not in CELL_TYPES:
        raise ValueError(f"target_cell_type must be one of {CELL_TYPES}")
    if not 0.0 < float(protocol["duty_cycle"]) <= 1.0:
        raise ValueError("duty_cycle must be in (0, 1]")
    if float(protocol["power_mw"]) <= 0:
        raise ValueError("power_mw must be positive")
    if float(protocol["frequency_hz"]) <= 0:
        raise ValueError("frequency_hz must be positive")
    if float(protocol["duration_ms"]) <= LIGHT_ONSET_MS:
        raise ValueError("duration_ms must exceed the pre-stimulus baseline")


def composite_score(
    target_fidelity: float,
    off_target_ratio: float,
    peak_delta_t_c: float,
    desensitization_ratio: float,
) -> float:
    fidelity_component = 40.0 * float(np.clip(target_fidelity, 0.0, 1.0))
    off_target_component = 25.0 * (1.0 - float(np.clip(off_target_ratio, 0.0, 1.0)))
    thermal_component = 20.0 * (
        1.0 - float(np.clip((peak_delta_t_c - 0.5) / 2.5, 0.0, 1.0))
    )
    desensitization_component = 15.0 * (
        1.0 - float(np.clip(desensitization_ratio, 0.0, 1.0))
    )
    return float(
        np.clip(
            fidelity_component
            + off_target_component
            + thermal_component
            + desensitization_component,
            0.0,
            100.0,
        )
    )


COMMERCIAL_WAVELENGTHS_NM = (470, 530, 590, 617, 635, 660, 735, 808, 980, 1040)


def _ansi_wavelength_factor(wavelength_nm: float) -> float:
    if 400.0 <= wavelength_nm <= 700.0:
        return 1.0
    if 700.0 < wavelength_nm <= 1050.0:
        return 10.0 ** (0.002 * (wavelength_nm - 700.0))
    return 1.0


def _mpe_energy_density_j_cm2(duration_s: float) -> float:
    exposure_s = min(max(duration_s, 1e-3), 10.0)
    return 1.1 * (exposure_s**0.25)


def _hardware_safety(protocol: dict[str, Any], optics: Any) -> dict[str, Any]:
    wavelength = float(protocol["wavelength_nm"])
    surface_mw_mm2 = float(optics.depth_profile_mw_mm2[0])
    surface_w_cm2 = surface_mw_mm2 * 0.1
    period_s = 1.0 / float(protocol["frequency_hz"])
    pulse_width_s = float(protocol["duty_cycle"]) * period_s
    duration_s = float(protocol["duration_ms"]) / 1000.0
    average_w_cm2 = surface_w_cm2 * float(protocol["duty_cycle"])

    correction = _ansi_wavelength_factor(wavelength)
    cw_mpe_w_cm2 = 0.2 * correction
    pulse_mpe_j_cm2 = _mpe_energy_density_j_cm2(pulse_width_s) * correction
    train_mpe_j_cm2 = _mpe_energy_density_j_cm2(duration_s) * correction

    pulse_energy_j_cm2 = surface_w_cm2 * pulse_width_s
    train_energy_j_cm2 = average_w_cm2 * duration_s

    peak_ratio = surface_w_cm2 / cw_mpe_w_cm2
    pulse_ratio = pulse_energy_j_cm2 / pulse_mpe_j_cm2
    average_ratio = average_w_cm2 / cw_mpe_w_cm2
    train_ratio = train_energy_j_cm2 / train_mpe_j_cm2
    worst_ratio = max(peak_ratio, pulse_ratio, average_ratio, train_ratio)
    margin = 1.0 / worst_ratio if worst_ratio > 0 else float("inf")
    status = (
        "pass" if worst_ratio <= 1.0 else ("warn" if worst_ratio <= 2.0 else "fail")
    )
    nearest = min(COMMERCIAL_WAVELENGTHS_NM, key=lambda item: abs(item - wavelength))

    return {
        "surface_irradiance_mw_mm2": round(surface_mw_mm2, 4),
        "surface_irradiance_w_cm2": round(surface_w_cm2, 5),
        "pulse_energy_density_mj_cm2": round(pulse_energy_j_cm2 * 1000.0, 4),
        "average_irradiance_w_cm2": round(average_w_cm2, 5),
        "wavelength_correction_ca": round(correction, 4),
        "mpe_cw_w_cm2": round(cw_mpe_w_cm2, 4),
        "mpe_pulse_mj_cm2": round(pulse_mpe_j_cm2 * 1000.0, 3),
        "mpe_train_mj_cm2": round(train_mpe_j_cm2 * 1000.0, 2),
        "peak_exposure_ratio": round(peak_ratio, 3),
        "pulse_exposure_ratio": round(pulse_ratio, 3),
        "average_exposure_ratio": round(average_ratio, 3),
        "train_exposure_ratio": round(train_ratio, 3),
        "worst_exposure_ratio": round(worst_ratio, 3),
        "margin_factor": round(margin, 3),
        "status": status,
        "standard": (
            "ANSI Z136.1 / IEC 60825-1 skin MPE screening - "
            "not a certified LSO determination"
        ),
        "commercial_wavelength_nm": nearest,
        "commercial_wavelength_exact": abs(nearest - wavelength) < 1e-6,
        "commercial_wavelengths_available_nm": list(COMMERCIAL_WAVELENGTHS_NM),
    }


def _stim_windows(protocol: dict[str, Any]) -> list[tuple[float, float]]:
    duration = float(protocol["duration_ms"])
    period = 1000.0 / float(protocol["frequency_hz"])
    width = float(protocol["duty_cycle"]) * period
    windows: list[tuple[float, float]] = []
    onset = LIGHT_ONSET_MS
    while onset < duration:
        windows.append((onset, min(onset + width, duration)))
        onset += period
    return windows


def _post_mortem(
    protocol: dict[str, Any],
    optics: Any,
    opsin_result: Any,
    circuit: Any,
) -> dict[str, Any]:
    depth = optics.depth_mm
    profile = optics.depth_profile_mw_mm2
    surface = float(profile[0])
    denominator = surface if surface > 0 else 1.0
    at_scalp_exit = float(np.interp(3.0, depth, profile))
    at_skull_exit = float(np.interp(10.0, depth, profile))
    target_depth = float(protocol["target_depth_mm"])
    at_target = float(np.interp(target_depth, depth, profile))

    thermal = optics.delta_t_c.max(axis=1)
    peak_delta_t = float(thermal.max())
    peak_depth = float(depth[int(np.argmax(thermal))])
    stack = layer_stack(int(protocol["wavelength_nm"]))
    peak_layer = stack.names[int(layer_indices(stack, np.array([peak_depth]))[0])]

    counts = cell_counts(200)
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, count in counts.items():
        offsets[name] = (cursor, cursor + count)
        cursor += count

    times = np.asarray(circuit.spike_times_ms, dtype=float)
    ids = np.asarray(circuit.spike_neuron_ids, dtype=int)
    windows = _stim_windows(protocol)
    train_end = float(protocol["duration_ms"])
    in_train = (times >= LIGHT_ONSET_MS) & (times <= train_end)

    def in_window(moment: float) -> bool:
        return any(start <= moment <= end for start, end in windows)

    target_name = str(protocol["target_cell_type"])
    pulse_time_s = sum(end - start for start, end in windows) / 1000.0
    train_time_s = max(train_end - LIGHT_ONSET_MS, 0.0) / 1000.0
    gap_time_s = max(train_time_s - pulse_time_s, 0.0)
    attribution_counts: dict[str, int] = {"rebound": 0}
    for name in counts:
        if name == target_name:
            continue
        low, high = offsets[name]
        mask = in_train & (ids >= low) & (ids < high)
        population_times = times[mask]
        in_pulse = sum(1 for moment in population_times if in_window(moment))
        out_pulse = population_times.size - in_pulse
        pre_rate = float(circuit.rates_hz[name]["pre_hz"])
        expected_out = pre_rate * gap_time_s * counts[name]
        attribution_counts[f"{name}_recruitment"] = in_pulse
        attribution_counts["rebound"] += int(max(0.0, out_pulse - expected_out))
    total_attributed = sum(attribution_counts.values())
    attribution = {
        key: (round(value / total_attributed, 3) if total_attributed else 0.0)
        for key, value in attribution_counts.items()
    }
    dominant = (
        max(attribution_counts, key=lambda key: attribution_counts[key])
        if total_attributed
        else None
    )

    open_probability = np.asarray(opsin_result.open_probability, dtype=float)
    opsin_time = np.asarray(opsin_result.time_ms, dtype=float)
    pulse_peaks: list[float] = []
    for start, end in windows:
        mask = (opsin_time >= start) & (opsin_time <= end)
        pulse_peaks.append(float(open_probability[mask].max()) if mask.any() else 0.0)
    recoveries: list[float] = []
    for index in range(1, len(windows)):
        gap_start = windows[index - 1][1]
        gap_end = windows[index][0]
        mask = (opsin_time > gap_start) & (opsin_time < gap_end)
        previous_peak = pulse_peaks[index - 1]
        if mask.any() and previous_peak > 0:
            recoveries.append(float(open_probability[mask].min()) / previous_peak)
    first_peak = pulse_peaks[0] if pulse_peaks else 0.0
    last_peak = pulse_peaks[-1] if pulse_peaks else 0.0
    peak_drop = (1 - last_peak / first_peak) * 100 if first_peak > 0 else 0.0

    return {
        "optical": {
            "surface_fluence_mw_mm2": round(surface, 6),
            "scalp_exit_fluence_mw_mm2": round(at_scalp_exit, 6),
            "skull_exit_fluence_mw_mm2": round(at_skull_exit, 6),
            "target_fluence_mw_mm2": round(at_target, 6),
            "pct_surface_lost_scalp": round(
                (surface - at_scalp_exit) / denominator * 100, 2
            ),
            "pct_surface_lost_skull": round(
                (at_scalp_exit - at_skull_exit) / denominator * 100, 2
            ),
            "pct_surface_remaining_target": round(at_target / denominator * 100, 3),
        },
        "thermal": {
            "peak_delta_t_c": round(peak_delta_t, 4),
            "peak_depth_mm": round(peak_depth, 2),
            "peak_layer": peak_layer,
            "margin_to_limit_c": round(1.0 - peak_delta_t, 4),
        },
        "off_target": {
            "total_ratio": round(float(circuit.off_target_ratio), 4),
            "excess_rate_hz": {
                name: round(
                    circuit.rates_hz[name]["light_hz"]
                    - circuit.rates_hz[name]["pre_hz"],
                    3,
                )
                for name in counts
            },
            "attribution": attribution,
            "dominant_cause": dominant,
        },
        "desensitization": {
            "pulse_count": len(windows),
            "pulse1_peak_open": round(first_peak, 4),
            "pulse_last_peak_open": round(last_peak, 4),
            "peak_drop_pct": round(peak_drop, 2),
            "interpulse_recovery_fraction": (
                round(float(np.mean(recoveries)), 4) if recoveries else 0.0
            ),
        },
    }


def _downsample(
    values: np.ndarray | list[float], max_points: int = MAX_SERIES_POINTS
) -> list[float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return []
    if array.size <= max_points:
        return [round(float(value), 6) for value in array]
    indices = np.linspace(0, array.size - 1, max_points).round().astype(int)
    return [round(float(value), 6) for value in array[indices]]


def evaluate_protocol(protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = {**PROTOCOL_DEFAULTS, **(protocol or {})}
    _validate(merged)

    optics = simulate_optics_heat(
        wavelength_nm=int(merged["wavelength_nm"]),
        power_mw=float(merged["power_mw"]),
        fiber_radius_mm=float(merged["fiber_radius_mm"]),
        target_depth=float(merged["target_depth_mm"]),
    )
    opsin_result = simulate_photocycle(merged, optics.target_irradiance_mw_mm2)
    counts = cell_counts(200)
    spec = opsin_spec(str(merged["opsin"]))
    rates = spec["rates"]
    activation_threshold_mw_mm2 = (
        float(rates["k_close_per_s"]) + float(rates["k_des_per_s"])
    ) / float(rates["k_act_per_mw_mm2"])
    circuit = run_circuit(
        conductance_ns=opsin_result.conductance_ns,
        conductance_time_ms=opsin_result.time_ms,
        target_cell_type=str(merged["target_cell_type"]),
        opsin_kind=str(spec["kind"]),
        reversal_potential_mv=float(spec["reversal_potential_mv"]),
        frequency_hz=float(merged["frequency_hz"]),
        duty_cycle=float(merged["duty_cycle"]),
        light_onset_ms=LIGHT_ONSET_MS,
        counts=counts,
    )
    cohort = evaluate_cohort(
        merged, float(circuit.target_fidelity), reference_optics=optics
    )

    metrics = {
        "target_fidelity": round(circuit.target_fidelity, 4),
        "peak_delta_t_c": round(optics.peak_delta_t_c, 4),
        "desensitization_ratio": round(opsin_result.desensitization_ratio, 4),
        "off_target_ratio": round(circuit.off_target_ratio, 4),
        "composite_score": round(
            composite_score(
                circuit.target_fidelity,
                circuit.off_target_ratio,
                optics.peak_delta_t_c,
                opsin_result.desensitization_ratio,
            ),
            2,
        ),
    }

    radial_stride = max(1, int(np.ceil(optics.radial_mm.size / 21)))
    depth_stride = max(1, int(np.ceil(optics.depth_mm.size / 51)))
    raster_stride = max(1, int(np.ceil(circuit.spike_times_ms.size / RASTER_LIMIT)))
    order = np.argsort(circuit.spike_times_ms, kind="stable")

    return {
        "protocol": {
            **merged,
            "target_depth_mm": float(merged["target_depth_mm"]),
        },
        "metrics": metrics,
        "post_mortem": _post_mortem(merged, optics, opsin_result, circuit),
        "cohort": cohort,
        "hardware_safety": _hardware_safety(merged, optics),
        "target": {
            "cell_type": merged["target_cell_type"],
            "depth_mm": optics.target_depth_mm,
            "irradiance_mw_mm2": round(optics.target_irradiance_mw_mm2, 6),
            "opsin": merged["opsin"],
            "opsin_kind": spec["kind"],
        },
        "series": {
            "time_ms": _downsample(opsin_result.time_ms),
            "light_mw_mm2": _downsample(opsin_result.light_mw_mm2),
            "recovery_light_mw_mm2": _downsample(opsin_result.recovery_light_mw_mm2),
            "photocurrent_pa": _downsample(opsin_result.photocurrent_pa),
            "membrane_mv": _downsample(circuit.membrane_mv),
            "spike_raster": {
                "neuron_ids": [
                    int(value)
                    for value in circuit.spike_neuron_ids[order][::raster_stride]
                ],
                "times_ms": [
                    round(float(value), 4)
                    for value in circuit.spike_times_ms[order][::raster_stride]
                ],
            },
        },
        "fluence": {
            "radial_mm": [
                round(float(value), 3) for value in optics.radial_mm[::radial_stride]
            ],
            "depth_mm": [
                round(float(value), 3) for value in optics.depth_mm[::depth_stride]
            ],
            "matrix_mw_mm2": [
                [round(float(value), 5) for value in row[::radial_stride]]
                for row in optics.fluence_mw_mm2[::depth_stride]
            ],
            "unit": "mW/mm2",
        },
        "depth_profile": {
            "depth_mm": [
                round(float(value), 3) for value in optics.depth_mm[::depth_stride]
            ],
            "fluence_mw_mm2": [
                round(float(value), 6)
                for value in optics.depth_profile_mw_mm2[::depth_stride]
            ],
            "delta_t_c": [
                round(float(value), 6)
                for value in optics.delta_t_c.max(axis=1)[::depth_stride]
            ],
            "activation_threshold_mw_mm2": round(activation_threshold_mw_mm2, 6),
        },
        "cell_counts": counts,
        "runtime_s": round(circuit.runtime_s, 3),
    }


@lru_cache(maxsize=1)
def run_baseline() -> dict[str, Any]:
    return evaluate_protocol(BASELINE_PROTOCOL)
