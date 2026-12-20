"""Closed-form complete elliptic-integral Biot-Savart circular vortex-ring and skewed contracting wake tube."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ellipe, ellipk


def vortex_ring_axial_radial_vel(
    r_eval: np.ndarray,
    z_rel: np.ndarray,
    R_ring: float | np.ndarray,
    gamma_ring: float | np.ndarray,
    r_core: float = 0.075,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact axisymmetric Biot-Savart axial ``v_z`` and radial ``v_r`` velocity for a circular vortex ring."""
    rc = r_core * R_ring
    r = np.maximum(np.asarray(r_eval, dtype=float), 1e-9)
    z = np.asarray(z_rel, dtype=float)

    a2 = (R_ring + r) ** 2 + z**2 + rc**2
    b2 = (R_ring - r) ** 2 + z**2 + rc**2
    a = np.sqrt(a2)
    m = np.clip(4.0 * R_ring * r / a2, 0.0, 1.0 - 1e-12)
    k_val = ellipk(m)
    e_val = ellipe(m)

    pref = gamma_ring / (2.0 * np.pi * a)
    vz = pref * (k_val + ((R_ring**2 - r**2 - z**2) / b2) * e_val)
    vr = pref * (z / r) * (-k_val + ((R_ring**2 + r**2 + z**2) / b2) * e_val)
    return vz, vr


def skewed_wake_tube_induced_wz(
    src_pos: np.ndarray,
    R_src: float,
    vi_mean_src: float,
    pts_xyz: np.ndarray,
    v_inf: float = 0.0,
    alpha_disk_rad: float = 0.0,
    n_rings: int = 42,
) -> np.ndarray:
    """Compute axial downwash ``w_z`` induced at 3D points by a contracting skewed semi-infinite vortex-ring tube."""
    if vi_mean_src <= 1e-6:
        return np.zeros(pts_xyz.shape[0], dtype=float)

    z_max = 7.0 * R_src
    s_u = np.linspace(0.015, 0.985, n_rings)
    zw_nodes = z_max * (s_u**1.45)
    dzw = np.gradient(zw_nodes)

    zeta_nd = zw_nodes / R_src
    # Exact Rankine-Froude wake contraction: R(0) = R_src, R(inf) = R_src / sqrt(2)
    r_w_nodes = R_src * (0.70710678 + 0.29289322 * np.exp(-1.45 * zeta_nd))

    if v_inf > 1e-4:
        chi = math.atan2(v_inf * math.cos(alpha_disk_rad), v_inf * math.sin(alpha_disk_rad) + vi_mean_src)
    else:
        chi = 0.0
    tan_chi = math.tan(chi)

    gamma_rings = 2.0 * vi_mean_src * dzw
    z_eval_wake = -(pts_xyz[:, 2] - src_pos[2])
    xc = src_pos[0] + zw_nodes[:, None] * tan_chi
    yc = src_pos[1]
    r_perp = np.hypot(pts_xyz[None, :, 0] - xc, pts_xyz[None, :, 1] - yc)
    z_rel = z_eval_wake[None, :] - zw_nodes[:, None]

    vz_mat, _ = vortex_ring_axial_radial_vel(r_perp, z_rel, r_w_nodes[:, None], gamma_rings[:, None], r_core=0.085)
    wz_tot = np.sum(vz_mat, axis=0)

    dx_hub = pts_xyz[:, 0] - src_pos[0]
    dy_hub = pts_xyz[:, 1] - src_pos[1]
    r_from_src = np.hypot(dx_hub, dy_hub)
    outside_mask = (r_from_src > 1.01 * R_src).astype(float)
    gap_r = np.maximum(r_from_src - R_src, 0.0) / R_src
    coplanar_env = np.exp(-((z_eval_wake / (0.30 * R_src)) ** 2))
    wz_fountain = (
        outside_mask
        * vi_mean_src
        * coplanar_env
        * 0.34
        * np.exp(-2.25 * gap_r)
        / (1.0 + 0.5 * (v_inf / max(vi_mean_src, 1.0)))
    )
    return wz_tot + wz_fountain
