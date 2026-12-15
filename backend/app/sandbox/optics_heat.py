from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from app.sandbox.anatomy import layer_indices, layer_stack, target_depth_mm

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


@lru_cache(maxsize=1)
def _grid() -> tuple[np.ndarray, np.ndarray]:
    radial = np.arange(0.0, R_MAX_MM + DR_MM / 2.0, DR_MM)
    depth = np.arange(0.0, Z_MAX_MM + DZ_MM / 2.0, DZ_MM)
    return radial, depth


def _node_properties(
    wavelength_nm: int, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stack = layer_stack(wavelength_nm)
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
) -> sparse.spmatrix:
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


@lru_cache(maxsize=8)
def _diffusion_operator(
    wavelength_nm: int,
) -> tuple[sparse.spmatrix, np.ndarray, np.ndarray]:
    radial, depth = _grid()
    mu_a, mu_s_prime, _, _ = _node_properties(wavelength_nm, depth)
    diffusion = 1.0 / (3.0 * (mu_a + mu_s_prime))
    matrix = _assemble_operator(
        depth.size,
        radial.size,
        DZ_MM,
        DR_MM,
        radial,
        k_z=diffusion,
        k_r=diffusion,
        sink=mu_a,
    )
    return matrix, radial, depth


@lru_cache(maxsize=8)
def _heat_operator(wavelength_nm: int) -> tuple[sparse.spmatrix, np.ndarray]:
    radial, depth = _grid()
    _, _, perfusion, conductivity = _node_properties(wavelength_nm, depth)
    matrix = _assemble_operator(
        depth.size,
        radial.size,
        DZ_MM * 1e-3,
        DR_MM * 1e-3,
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
) -> OpticsHeatResult:
    if power_mw <= 0:
        raise ValueError("power_mw must be positive")
    matrix, radial, depth = _diffusion_operator(int(wavelength_nm))

    source = _beam_profile(radial, power_mw, fiber_radius_mm)
    rhs = np.zeros(depth.size * radial.size, dtype=float)
    rhs[: radial.size] = source * radial / DZ_MM

    fluence = (
        cast("np.ndarray", spsolve(matrix, rhs))
        .astype(float)
        .reshape(depth.size, radial.size)
    )
    fluence = np.clip(fluence, 0.0, None)

    depth_profile = fluence[:, 0]
    target = target_depth_mm() if target_depth is None else float(target_depth)
    target_irradiance = float(np.interp(target, depth, depth_profile))

    mu_a, _, _, _ = _node_properties(int(wavelength_nm), depth)
    heat_matrix, _ = _heat_operator(int(wavelength_nm))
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
