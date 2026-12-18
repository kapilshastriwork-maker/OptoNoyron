from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

CELL_TYPES = ("pyramidal", "pv", "sst")


def _load_json(name: str) -> dict[str, Any]:
    with (DATA_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_anatomy() -> dict[str, Any]:
    return _load_json("anatomy_baseline.json")


@lru_cache(maxsize=1)
def load_opsins() -> dict[str, Any]:
    return _load_json("opsin_params.json")["opsins"]


def target_depth_mm() -> float:
    return float(load_anatomy()["target_depth_mm"])


def cell_ratios() -> dict[str, float]:
    return dict(load_anatomy()["cell_ratios"])


def cell_counts(total: int = 200) -> dict[str, int]:
    ratios = cell_ratios()
    counts = {name: int(round(total * ratio)) for name, ratio in ratios.items()}
    remainder = total - sum(counts.values())
    if remainder:
        counts["pyramidal"] += remainder
    return counts


def opsin_spec(name: str) -> dict[str, Any]:
    opsins = load_opsins()
    if name not in opsins:
        raise KeyError(f"Unknown opsin '{name}'. Available: {sorted(opsins)}")
    return opsins[name]


def available_opsins() -> tuple[str, ...]:
    return tuple(load_opsins())


@dataclass(frozen=True)
class LayerStack:
    names: tuple[str, ...]
    boundaries_mm: np.ndarray
    mu_a_mm: np.ndarray
    mu_s_prime_mm: np.ndarray
    perfusion_w_m3k: np.ndarray
    conductivity_w_mk: np.ndarray


_ANATOMY_REGISTRY: dict[tuple, dict[str, Any]] = {}


def _anatomy_signature(anatomy: dict[str, Any]) -> tuple:
    return tuple(
        (
            layer["name"],
            float(layer["thickness_mm"]),
            float(layer["perfusion_w_m3k"]),
            float(layer["conductivity_w_mk"]),
            tuple(
                sorted(
                    (
                        str(wavelength),
                        float(values["mu_a_mm"]),
                        float(values["mu_s_mm"]),
                        float(values["g"]),
                    )
                    for wavelength, values in layer["optical"].items()
                )
            ),
        )
        for layer in anatomy["layers"]
    )


def layer_stack(
    wavelength_nm: int, anatomy: dict[str, Any] | None = None
) -> LayerStack:
    active = anatomy if anatomy is not None else load_anatomy()
    signature = _anatomy_signature(active)
    _ANATOMY_REGISTRY[signature] = active
    return _layer_stack_cached(signature, int(wavelength_nm))


@lru_cache(maxsize=64)
def _layer_stack_cached(signature: tuple, wavelength_nm: int) -> LayerStack:
    anatomy = _ANATOMY_REGISTRY[signature]
    key = str(int(wavelength_nm))
    names: list[str] = []
    boundaries = [0.0]
    mu_a: list[float] = []
    mu_s_prime: list[float] = []
    perfusion: list[float] = []
    conductivity: list[float] = []
    for layer in anatomy["layers"]:
        optical = layer["optical"][key]
        names.append(layer["name"])
        boundaries.append(boundaries[-1] + float(layer["thickness_mm"]))
        mu_a.append(float(optical["mu_a_mm"]))
        mu_s_prime.append(float(optical["mu_s_mm"]) * (1.0 - float(optical["g"])))
        perfusion.append(float(layer["perfusion_w_m3k"]))
        conductivity.append(float(layer["conductivity_w_mk"]))
    return LayerStack(
        names=tuple(names),
        boundaries_mm=np.asarray(boundaries, dtype=float),
        mu_a_mm=np.asarray(mu_a, dtype=float),
        mu_s_prime_mm=np.asarray(mu_s_prime, dtype=float),
        perfusion_w_m3k=np.asarray(perfusion, dtype=float),
        conductivity_w_mk=np.asarray(conductivity, dtype=float),
    )


def layer_indices(stack: LayerStack, depth_mm: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(stack.boundaries_mm[1:], depth_mm, side="right")
    return np.clip(idx, 0, len(stack.names) - 1)
