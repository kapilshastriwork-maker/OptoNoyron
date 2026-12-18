from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from app.sandbox.anatomy import load_anatomy, target_depth_mm
from app.sandbox.optics_heat import OpticsHeatResult, simulate_optics_heat
from app.sandbox.opsin import simulate_photocycle

SAFE_DELTA_T_LIMIT_C = 1.0
EFFECTIVE_FIDELITY_THRESHOLD = 0.65
COHORT_RADIAL_STEP_MM = 0.4
COHORT_DEPTH_STEP_MM = 0.2

MELANIN_SCALP_ABSORPTION_SCALE: dict[int, float] = {
    470: 2.5,
    590: 2.0,
    635: 1.6,
    808: 1.4,
}

COHORT_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "reference",
        "label": "Reference Adult",
        "target_offset_mm": 0.0,
        "radial_offset_mm": 0.0,
        "skull_thickness_mm": None,
        "melanin": False,
    },
    {
        "id": "thick_skull",
        "label": "Thick Skull",
        "target_offset_mm": 3.5,
        "radial_offset_mm": 0.0,
        "skull_thickness_mm": 10.5,
        "melanin": False,
    },
    {
        "id": "high_melanin",
        "label": "High Scalp Melanin (Fitzpatrick V-VI)",
        "target_offset_mm": 0.0,
        "radial_offset_mm": 0.0,
        "skull_thickness_mm": None,
        "melanin": True,
    },
    {
        "id": "deep_target",
        "label": "Deep Cortical Target",
        "target_offset_mm": 1.5,
        "radial_offset_mm": 0.0,
        "skull_thickness_mm": None,
        "melanin": False,
    },
    {
        "id": "misaligned_thin_skull",
        "label": "Beam Misalignment / Thin Skull",
        "target_offset_mm": -1.0,
        "radial_offset_mm": 1.75,
        "skull_thickness_mm": 6.0,
        "melanin": False,
    },
)


def _profile_anatomy(profile: dict[str, Any], wavelength_nm: int) -> dict[str, Any]:
    anatomy = copy.deepcopy(load_anatomy())
    for layer in anatomy["layers"]:
        if profile["skull_thickness_mm"] is not None and layer["name"] == "Skull":
            layer["thickness_mm"] = float(profile["skull_thickness_mm"])
        if profile["melanin"] and layer["name"] == "Scalp":
            key = str(int(wavelength_nm))
            scale = MELANIN_SCALP_ABSORPTION_SCALE.get(int(wavelength_nm), 1.5)
            layer["optical"][key]["mu_a_mm"] = (
                float(layer["optical"][key]["mu_a_mm"]) * scale
            )
    return anatomy


def _fluence_at(optics: OpticsHeatResult, depth_mm: float, radius_mm: float) -> float:
    if radius_mm <= 0:
        return float(np.interp(depth_mm, optics.depth_mm, optics.depth_profile_mw_mm2))
    per_row = np.asarray(
        [np.interp(radius_mm, optics.radial_mm, row) for row in optics.fluence_mw_mm2]
    )
    return float(np.interp(depth_mm, optics.depth_mm, per_row))


def evaluate_cohort(
    protocol: dict[str, Any],
    reference_fidelity: float,
    reference_optics: OpticsHeatResult | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    wavelength = int(protocol["wavelength_nm"])
    base_target = float(protocol.get("target_depth_mm", target_depth_mm()))
    power = float(protocol["power_mw"])
    fiber = float(protocol["fiber_radius_mm"])

    patients: list[dict[str, Any]] = []
    for profile in COHORT_PROFILES:
        if profile["id"] == "reference" and reference_optics is not None:
            optics = reference_optics
            target = float(reference_optics.target_depth_mm)
            irradiance = float(reference_optics.target_irradiance_mw_mm2)
        else:
            anatomy = _profile_anatomy(profile, wavelength)
            target = base_target + float(profile["target_offset_mm"])
            optics = simulate_optics_heat(
                wavelength,
                power,
                fiber_radius_mm=fiber,
                target_depth=target,
                anatomy=anatomy,
                radial_step_mm=COHORT_RADIAL_STEP_MM,
                depth_step_mm=COHORT_DEPTH_STEP_MM,
            )
            irradiance = _fluence_at(optics, target, float(profile["radial_offset_mm"]))
        opsin_result = simulate_photocycle(protocol, irradiance)
        patients.append(
            {
                "id": profile["id"],
                "label": profile["label"],
                "target_depth_mm": round(target, 2),
                "radial_offset_mm": round(float(profile["radial_offset_mm"]), 2),
                "target_irradiance_mw_mm2": round(float(irradiance), 6),
                "peak_delta_t_c": round(float(optics.peak_delta_t_c), 4),
                "peak_open_probability": round(
                    float(opsin_result.open_probability.max()), 6
                ),
            }
        )

    reference_open = (
        next(
            (
                float(patient["peak_open_probability"])
                for patient in patients
                if patient["id"] == "reference"
            ),
            0.0,
        )
        or 1.0
    )

    for patient in patients:
        fidelity = float(
            np.clip(
                reference_fidelity
                * float(patient["peak_open_probability"])
                / reference_open,
                0.0,
                1.0,
            )
        )
        safe = float(patient["peak_delta_t_c"]) <= SAFE_DELTA_T_LIMIT_C
        effective = fidelity >= EFFECTIVE_FIDELITY_THRESHOLD
        patient.update(
            fidelity=round(fidelity, 4),
            safe=bool(safe),
            effective=bool(effective),
            status="pass" if safe and effective else "fail",
        )

    pass_count = sum(1 for patient in patients if patient["status"] == "pass")
    return {
        "pass_count": pass_count,
        "pass_fraction": round(pass_count / len(patients), 3),
        "pass_rate": f"{pass_count}/{len(patients)}",
        "worst_case_delta_t_c": round(
            max(float(patient["peak_delta_t_c"]) for patient in patients), 4
        ),
        "min_fidelity": round(
            min(float(patient["fidelity"]) for patient in patients), 4
        ),
        "fidelity_basis": "photocycle_scaled_surrogate",
        "effective_fidelity_threshold": EFFECTIVE_FIDELITY_THRESHOLD,
        "safe_delta_t_limit_c": SAFE_DELTA_T_LIMIT_C,
        "runtime_s": round(time.perf_counter() - started, 3),
        "patients": patients,
    }
