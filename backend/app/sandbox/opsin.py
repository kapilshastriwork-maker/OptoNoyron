from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import expm

from app.sandbox.anatomy import opsin_spec

SIM_DT_MS = 0.1
LIGHT_ONSET_MS = 100.0
V_HOLD_MV = -70.0
SECONDARY_RECOVERY_WAVELENGTH_NM = 590
PULSE_PATTERNS = ("square", "ramp", "chirped_burst", "dual_color_recovery")


@dataclass(frozen=True)
class LightWaveform:
    time_ms: np.ndarray
    primary_mw_mm2: np.ndarray
    recovery_mw_mm2: np.ndarray


@dataclass(frozen=True)
class OpsinResult:
    time_ms: np.ndarray
    light_mw_mm2: np.ndarray
    recovery_light_mw_mm2: np.ndarray
    photocurrent_pa: np.ndarray
    open_probability: np.ndarray
    desensitized_fraction: np.ndarray
    conductance_ns: np.ndarray
    desensitization_ratio: float


def spectral_weight(opsin_name: str, wavelength_nm: float) -> float:
    spec = opsin_spec(opsin_name)
    peak = float(spec["peak_wavelength_nm"])
    sigma = float(spec["spectral_sigma_nm"])
    return float(np.exp(-0.5 * ((float(wavelength_nm) - peak) / sigma) ** 2))


def recovery_boost(secondary_recovery_pulse: bool | float | int) -> float:
    if isinstance(secondary_recovery_pulse, bool):
        return 2.0 if secondary_recovery_pulse else 1.0
    value = float(secondary_recovery_pulse)
    return value if value > 0 else 1.0


def build_light_waveform(protocol: dict[str, Any]) -> LightWaveform:
    duration = float(protocol["duration_ms"])
    frequency = float(protocol["frequency_hz"])
    duty = float(protocol["duty_cycle"])
    pattern = str(protocol["pulse_pattern"])
    if pattern not in PULSE_PATTERNS:
        raise ValueError(
            f"pulse_pattern must be one of {PULSE_PATTERNS}, got '{pattern}'"
        )
    if not 0.0 < duty <= 1.0:
        raise ValueError("duty_cycle must be in (0, 1]")

    time_ms = np.arange(0.0, duration, SIM_DT_MS)
    period = 1000.0 / frequency
    width = duty * period
    active = time_ms >= LIGHT_ONSET_MS
    phase = (time_ms - LIGHT_ONSET_MS) % period

    primary = np.zeros_like(time_ms)
    recovery = np.zeros_like(time_ms)

    if pattern in ("square", "dual_color_recovery"):
        primary[active & (phase < width)] = 1.0
    elif pattern == "ramp":
        in_pulse = active & (phase < width)
        primary[in_pulse] = phase[in_pulse] / width
    elif pattern == "chirped_burst":
        sweep = np.linspace(5.0, 40.0, time_ms.size)
        phase_sweep = np.cumsum(2.0 * np.pi * sweep * SIM_DT_MS / 1000.0)
        primary[active & (np.mod(phase_sweep, 2.0 * np.pi) < 2.0 * np.pi * duty)] = 1.0

    if (
        pattern == "dual_color_recovery"
        and recovery_boost(protocol.get("secondary_recovery_pulse", False)) > 1.0
    ):
        recovery_window = 0.3 * max(period - width, 0.0)
        recovery_phase = (time_ms - LIGHT_ONSET_MS - width) % period
        in_gap = active & (phase >= width)
        recovery[in_gap & (recovery_phase < recovery_window)] = 0.25

    return LightWaveform(
        time_ms=time_ms, primary_mw_mm2=primary, recovery_mw_mm2=recovery
    )


def _propagate_photocycle(
    k_act: np.ndarray,
    k_rec: np.ndarray,
    k23: float,
    k_close: float,
    k_des: float,
    dt_s: float,
) -> np.ndarray:
    cache: dict[tuple[float, float], np.ndarray] = {}
    states = np.empty((k_act.size, 4), dtype=float)
    states[0] = (1.0, 0.0, 0.0, 0.0)
    for idx in range(1, k_act.size):
        act = float(k_act[idx - 1])
        rec = float(k_rec[idx - 1])
        key = (round(act, 6), round(rec, 6))
        propagator = cache.get(key)
        if propagator is None:
            matrix = np.array(
                [
                    [-act, 0.0, k_close, rec],
                    [act, -k23, 0.0, 0.0],
                    [0.0, k23, -(k_close + k_des), 0.0],
                    [0.0, 0.0, k_des, -rec],
                ]
            )
            propagator = expm(matrix * dt_s)
            cache[key] = propagator
        states[idx] = propagator @ states[idx - 1]
    return np.clip(states, 0.0, 1.0)


def simulate_photocycle(
    protocol: dict[str, Any], target_irradiance_mw_mm2: float
) -> OpsinResult:
    opsin_name = str(protocol["opsin"])
    spec = opsin_spec(opsin_name)
    rates = spec["rates"]

    waveform = build_light_waveform(protocol)
    time_ms = waveform.time_ms
    primary_irradiance = waveform.primary_mw_mm2 * float(target_irradiance_mw_mm2)
    recovery_irradiance = waveform.recovery_mw_mm2 * float(target_irradiance_mw_mm2)

    primary_weight = spectral_weight(opsin_name, float(protocol["wavelength_nm"]))
    recovery_weight = spectral_weight(opsin_name, SECONDARY_RECOVERY_WAVELENGTH_NM)
    effective_irradiance = (
        primary_weight * primary_irradiance + recovery_weight * recovery_irradiance
    )

    k_act = float(rates["k_act_per_mw_mm2"]) * effective_irradiance
    k23 = float(rates["k23_per_s"])
    k_close = float(rates["k_close_per_s"])
    k_des = float(rates["k_des_per_s"])
    k_rec = float(rates["k_rec_per_s"])

    boost = recovery_boost(protocol.get("secondary_recovery_pulse", False))
    recovery_active = recovery_irradiance > 0
    k_rec_series = np.where(recovery_active, k_rec * boost, k_rec)

    states = _propagate_photocycle(
        k_act=k_act,
        k_rec=k_rec_series,
        k23=k23,
        k_close=k_close,
        k_des=k_des,
        dt_s=SIM_DT_MS / 1000.0,
    )
    open_probability = states[:, 2]
    desensitized_fraction = states[:, 3]

    conductance_ns = float(spec["conductance_ns"]) * open_probability
    photocurrent_pa = conductance_ns * (
        V_HOLD_MV - float(spec["reversal_potential_mv"])
    )

    desensitization_ratio = float(np.clip(desensitized_fraction[-1], 0.0, 1.0))

    return OpsinResult(
        time_ms=time_ms,
        light_mw_mm2=primary_irradiance,
        recovery_light_mw_mm2=recovery_irradiance,
        photocurrent_pa=photocurrent_pa,
        open_probability=open_probability,
        desensitized_fraction=desensitized_fraction,
        conductance_ns=conductance_ns,
        desensitization_ratio=desensitization_ratio,
    )
