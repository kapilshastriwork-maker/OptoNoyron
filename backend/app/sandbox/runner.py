from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from app.sandbox.anatomy import CELL_TYPES, available_opsins, cell_counts, opsin_spec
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
        },
        "cell_counts": counts,
        "runtime_s": round(circuit.runtime_s, 3),
    }


@lru_cache(maxsize=1)
def run_baseline() -> dict[str, Any]:
    return evaluate_protocol(BASELINE_PROTOCOL)
