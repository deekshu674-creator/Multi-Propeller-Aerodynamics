"""Coupled multi-rotor Picard iteration with secant collective-pitch thrust re-trim."""

from __future__ import annotations

import math

import numpy as np

from .bemt import RotorDiskBEMT
from .vortex_wake import skewed_wake_tube_induced_wz


def solve_coupled_array(
    rotors: list[RotorDiskBEMT],
    v_inf: float = 0.0,
    alpha_disk_deg: float = 0.0,
    trim_thrust: bool = True,
    omega_relax: float = 0.42,
    max_iter: int = 28,
) -> dict:
    """Solve coupled N-rotor mutual wake interference with optional per-rotor thrust re-trim."""
    alpha_rad = math.radians(alpha_disk_deg)
    n_rot = len(rotors)
    zeros_grid = [np.zeros((r.n_psi, r.n_r)) for r in rotors]
    iso_states = [r.evaluate_disk_state(zeros_grid[k], 0.0, v_inf, alpha_rad) for k, r in enumerate(rotors)]

    vi_means = np.array([st["vi_disk_mean"] for st in iso_states], dtype=float)
    dthetas = np.zeros(n_rot, dtype=float)
    residual_hist: list[float] = []
    states_curr = iso_states

    for it in range(1, max_iter + 1):
        ext_grids = []
        for k, rk in enumerate(rotors):
            wz_flat = np.zeros(rk.pts_flat.shape[0], dtype=float)
            for j, rj in enumerate(rotors):
                if j != k:
                    wz_flat += skewed_wake_tube_induced_wz(
                        rj.pos, rj.R, vi_means[j], rk.pts_flat, v_inf=v_inf, alpha_disk_rad=alpha_rad
                    )
            ext_grids.append(wz_flat.reshape(rk.n_psi, rk.n_r))

        new_vi_means = np.zeros(n_rot, dtype=float)
        states_curr = []
        for k, rk in enumerate(rotors):
            if trim_thrust:
                t_target = iso_states[k]["T"]
                dth0 = dthetas[k]
                f0 = rk.evaluate_disk_state(ext_grids[k], dth0, v_inf, alpha_rad)["T"] - t_target
                if abs(f0) > 1e-2:
                    dth1 = dth0 + math.radians(0.5)
                    for _ in range(4):
                        f1 = rk.evaluate_disk_state(ext_grids[k], dth1, v_inf, alpha_rad)["T"] - t_target
                        if abs(f1) < 1e-2:
                            break
                        dth_next = dth1 - f1 * (dth1 - dth0) / (f1 - f0 + 1e-9)
                        dth0, f0 = dth1, f1
                        dth1 = float(np.clip(dth_next, math.radians(-8.0), math.radians(14.0)))
                    dthetas[k] = dth1
            st_k = rk.evaluate_disk_state(ext_grids[k], dthetas[k], v_inf, alpha_rad)
            states_curr.append(st_k)
            new_vi_means[k] = st_k["vi_disk_mean"]

        rel_change = float(np.max(np.abs(new_vi_means - vi_means)) / max(np.max(vi_means), 1e-4))
        residual_hist.append(rel_change)
        vi_means = omega_relax * new_vi_means + (1.0 - omega_relax) * vi_means
        if rel_change < 1e-4 and it >= 3:
            break

    p_iso_tot = float(sum(s["P"] for s in iso_states))
    t_iso_tot = float(sum(s["T"] for s in iso_states))
    p_cpl_tot = float(sum(s["P"] for s in states_curr))
    t_cpl_tot = float(sum(s["T"] for s in states_curr))

    return {
        "iso_states": iso_states,
        "coupled_states": states_curr,
        "P_iso_tot": p_iso_tot,
        "P_cpl_tot": p_cpl_tot,
        "T_iso_tot": t_iso_tot,
        "T_cpl_tot": t_cpl_tot,
        "aif_pct": 100.0 * (p_cpl_tot - p_iso_tot) / p_iso_tot,
        "kappa_int": p_cpl_tot / p_iso_tot,
        "thrust_loss_pct": 100.0 * (t_iso_tot - t_cpl_tot) / t_iso_tot,
        "iters": len(residual_hist),
        "residuals": residual_hist,
    }


def make_coaxial_pair(z_over_d: float = 0.25, radius: float = 0.75) -> list[RotorDiskBEMT]:
    """Construct upper/lower counter-rotating coaxial rotor pair separated by ``z_over_d * 2R``."""
    dz = z_over_d * 2.0 * radius
    return [
        RotorDiskBEMT(1, radius=radius, position=(0.0, 0.0, 0.0), spin_dir=1),
        RotorDiskBEMT(2, radius=radius, position=(0.0, 0.0, -dz), spin_dir=-1),
    ]


def make_tandem_pair(spacing_over_d: float = 1.15, radius: float = 0.75) -> list[RotorDiskBEMT]:
    """Construct fore/aft tandem rotor pair separated along +X by ``spacing_over_d * 2R``."""
    dx = spacing_over_d * 2.0 * radius
    return [
        RotorDiskBEMT(1, radius=radius, position=(0.0, 0.0, 0.0), spin_dir=1),
        RotorDiskBEMT(2, radius=radius, position=(dx, 0.0, 0.0), spin_dir=-1),
    ]


def make_quad_array(spacing_over_d: float = 1.15, radius: float = 0.75) -> list[RotorDiskBEMT]:
    """Construct symmetric 4-rotor eVTOL quad array."""
    s = spacing_over_d * 2.0 * radius
    coords = [(-0.5 * s, -0.5 * s, 0.0), (-0.5 * s, 0.5 * s, 0.0), (0.5 * s, -0.5 * s, 0.0), (0.5 * s, 0.5 * s, 0.0)]
    dirs = [1, -1, -1, 1]
    return [RotorDiskBEMT(i + 1, radius=radius, position=c, spin_dir=d) for i, (c, d) in enumerate(zip(coords, dirs))]
