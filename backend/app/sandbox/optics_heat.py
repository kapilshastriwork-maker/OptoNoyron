from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, cast

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from app.sandbox.anatomy import (
    LayerStack,
    layer_indices,
    layer_stack,
    target_depth_mm,
)

R_MAX_MM = 20.0
Z_MAX_MM = 20.0
DR_MM = 0.2
DZ_MM = 0.1


@dataclass(frozen=True)
class OpticsHeatResult:
    wavelength_nm: int
    power_mw: float
    fiber_radius_mm: float
    radial_mm: np.ndarray
    depth_mm: np.ndarray
    fluence_mw_mm2: np.ndarray
    depth_profile_mw_mm2: np.ndarray
    target_depth_mm: float
    target_irradiance_mw_mm2: float
    delta_t_c: np.ndarray
    peak_delta_t_c: float


@lru_cache(maxsize=8)
def _grid(
    radial_step_mm: float = DR_MM, depth_step_mm: float = DZ_MM
) -> tuple[np.ndarray, np.ndarray]:
    radial = np.arange(0.0, R_MAX_MM + radial_step_mm / 2.0, radial_step_mm)
    depth = np.arange(0.0, Z_MAX_MM + depth_step_mm / 2.0, depth_step_mm)
    return radial, depth


def _node_properties(
    stack: LayerStack, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = layer_indices(stack, depth)
    return (
        stack.mu_a_mm[idx],
        stack.mu_s_prime_mm[idx],
        stack.perfusion_w_m3k[idx],
        stack.conductivity_w_mk[idx],
    )


def _assemble_operator(
    nz: int,
    nr: int,
    dz: float,
    dr_m: float,
    radial_m: np.ndarray,
    k_z: np.ndarray,
    k_r: np.ndarray,
    sink: np.ndarray,
) -> Any:
    """Finite-volume assembly of -div(k grad(u)) + sink*u on an axisymmetric (z, r) grid."""
    ii, jj = np.indices((nz, nr))
    node = (ii * nr + jj).ravel()
    rj = np.broadcast_to(radial_m[None, :], (nz, nr)).ravel()

    k_z_half = 2.0 * k_z[:-1] * k_z[1:] / (k_z[:-1] + k_z[1:])
    r_face = (np.arange(nr - 1) + 0.5) * dr_m

    z_up_mask = (ii < nz - 1).ravel()
    z_dn_mask = (ii > 0).ravel()
    r_up_mask = (jj < nr - 1).ravel()
    r_dn_mask = (jj > 0).ravel()

    z_up_c = np.zeros(nz * nr, dtype=float)
    z_up_c[z_up_mask] = (k_z_half[:, None] * radial_m[None, :] / (dz * dz)).ravel()
    z_dn_c = np.zeros(nz * nr, dtype=float)
    z_dn_c[z_dn_mask] = (k_z_half[:, None] * radial_m[None, :] / (dz * dz)).ravel()
    r_face_c = (k_r[:, None] * r_face[None, :] / (dr_m * dr_m)).ravel()
    r_up_c = np.zeros(nz * nr, dtype=float)
    r_up_c[r_up_mask] = r_face_c
    r_dn_c = np.zeros(nz * nr, dtype=float)
    r_dn_c[r_dn_mask] = r_face_c

    diag = z_up_c + z_dn_c + r_up_c + r_dn_c + sink[ii.ravel()] * rj

    rows = np.concatenate(
        [
            node[z_up_mask],
            node[z_dn_mask],
            node[r_up_mask],
            node[r_dn_mask],
        ]
    )
    cols = np.concatenate(
        [
            (node + nr)[z_up_mask],
            (node - nr)[z_dn_mask],
            (node + 1)[r_up_mask],
            (node - 1)[r_dn_mask],
        ]
    )
    vals = np.concatenate(
        [
            -z_up_c[z_up_mask],
            -z_dn_c[z_dn_mask],
            -r_up_c[r_up_mask],
            -r_dn_c[r_dn_mask],
        ]
    )

    boundary = ((ii == nz - 1) | (jj == nr - 1)).ravel()
    keep = ~boundary[rows]
    rows, cols, vals = rows[keep], cols[keep], vals[keep]

    fixed = node[boundary]
    rows = np.concatenate([rows, fixed, node[~boundary]])
    cols = np.concatenate([cols, fixed, node[~boundary]])
    vals = np.concatenate([vals, np.ones(fixed.size), diag[~boundary]])
    return sparse.coo_matrix((vals, (rows, cols)), shape=(nz * nr, nz * nr)).tocsc()


_STACK_REGISTRY: dict[tuple[tuple, str], LayerStack] = {}


def _stack_signature(stack: LayerStack) -> tuple:
    return (
        tuple(stack.boundaries_mm.tolist()),
        tuple(stack.mu_a_mm.tolist()),
        tuple(stack.mu_s_prime_mm.tolist()),
        tuple(stack.perfusion_w_m3k.tolist()),
        tuple(stack.conductivity_w_mk.tolist()),
    )


def _diffusion_operator(
    stack: LayerStack,
    radial_step_mm: float = DR_MM,
    depth_step_mm: float = DZ_MM,
) -> tuple[Any, np.ndarray, np.ndarray]:
    signature = (
        _stack_signature(stack),
        float(radial_step_mm),
        float(depth_step_mm),
    )
    _STACK_REGISTRY[(signature, "diffusion")] = stack
    return _diffusion_operator_cached(signature)


@lru_cache(maxsize=64)
def _diffusion_operator_cached(
    signature: tuple,
) -> tuple[Any, np.ndarray, np.ndarray]:
    stack = _STACK_REGISTRY[(signature, "diffusion")]
    _, radial_step_mm, depth_step_mm = signature
    radial, depth = _grid(radial_step_mm, depth_step_mm)
    mu_a, mu_s_prime, _, _ = _node_properties(stack, depth)
    diffusion = 1.0 / (3.0 * (mu_a + mu_s_prime))
    matrix = _assemble_operator(
        depth.size,
        radial.size,
        depth_step_mm,
        radial_step_mm,
        radial,
        k_z=diffusion,
        k_r=diffusion,
        sink=mu_a,
    )
    return matrix, radial, depth


def _heat_operator(
    stack: LayerStack,
    radial_step_mm: float = DR_MM,
    depth_step_mm: float = DZ_MM,
) -> tuple[Any, np.ndarray]:
    signature = (
        _stack_signature(stack),
        float(radial_step_mm),
        float(depth_step_mm),
    )
    _STACK_REGISTRY[(signature, "heat")] = stack
    return _heat_operator_cached(signature)


@lru_cache(maxsize=64)
def _heat_operator_cached(
    signature: tuple,
) -> tuple[Any, np.ndarray]:
    stack = _STACK_REGISTRY[(signature, "heat")]
    _, radial_step_mm, depth_step_mm = signature
    radial, depth = _grid(radial_step_mm, depth_step_mm)
    _, _, perfusion, conductivity = _node_properties(stack, depth)
    matrix = _assemble_operator(
        depth.size,
        radial.size,
        depth_step_mm * 1e-3,
        radial_step_mm * 1e-3,
        radial * 1e-3,
        k_z=conductivity,
        k_r=conductivity,
        sink=perfusion,
    )
    return matrix, radial


def _beam_profile(
    radial_mm: np.ndarray, power_mw: float, fiber_radius_mm: float
) -> np.ndarray:
    sigma = max(fiber_radius_mm, 1e-3) / np.sqrt(2.0)
    profile = np.exp(-(radial_mm**2) / (2.0 * sigma**2))
    return power_mw * profile / (2.0 * np.pi * sigma**2)


def simulate_optics_heat(
    wavelength_nm: int,
    power_mw: float,
    fiber_radius_mm: float = 1.5,
    target_depth: float | None = None,
    anatomy: dict[str, Any] | None = None,
    radial_step_mm: float = DR_MM,
    depth_step_mm: float = DZ_MM,
) -> OpticsHeatResult:
    if power_mw <= 0:
        raise ValueError("power_mw must be positive")
    stack = layer_stack(int(wavelength_nm), anatomy)
    matrix, radial, depth = _diffusion_operator(stack, radial_step_mm, depth_step_mm)

    source = _beam_profile(radial, power_mw, fiber_radius_mm)
    rhs = np.zeros(depth.size * radial.size, dtype=float)
    rhs[: radial.size] = source * radial / depth_step_mm

    fluence = (
        cast("np.ndarray", spsolve(matrix, rhs))
        .astype(float)
        .reshape(depth.size, radial.size)
    )
    fluence = np.clip(fluence, 0.0, None)

    depth_profile = fluence[:, 0]
    target = target_depth_mm() if target_depth is None else float(target_depth)
    target_irradiance = float(np.interp(target, depth, depth_profile))

    mu_a, _, _, _ = _node_properties(stack, depth)
    heat_matrix, _ = _heat_operator(stack, radial_step_mm, depth_step_mm)
    heat_rhs = np.zeros(depth.size * radial.size, dtype=float)
    absorbed = (mu_a * 1e3)[:, None] * (fluence * 1e3)
    heat_rhs[:] = (absorbed * (radial * 1e-3)[None, :]).ravel()
    delta_t = (
        cast("np.ndarray", spsolve(heat_matrix, heat_rhs))
        .astype(float)
        .reshape(depth.size, radial.size)
    )
    delta_t = np.clip(delta_t, 0.0, None)

    return OpticsHeatResult(
        wavelength_nm=int(wavelength_nm),
        power_mw=float(power_mw),
        fiber_radius_mm=float(fiber_radius_mm),
        radial_mm=radial,
        depth_mm=depth,
        fluence_mw_mm2=fluence,
        depth_profile_mw_mm2=depth_profile,
        target_depth_mm=target,
        target_irradiance_mw_mm2=target_irradiance,
        delta_t_c=delta_t,
        peak_delta_t_c=float(delta_t.max()),
    )
