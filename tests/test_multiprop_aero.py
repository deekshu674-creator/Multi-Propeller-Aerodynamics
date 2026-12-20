"""Automated scientific verification suite for multiprop_aero."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multiprop_aero import (
    RotorDiskBEMT,
    make_coaxial_pair,
    make_quad_array,
    make_tandem_pair,
    skewed_wake_tube_induced_wz,
    solve_coupled_array,
    vortex_ring_axial_radial_vel,
)


def test_isolated_bemt_hover_positivity_and_bounds() -> None:
    rotor = RotorDiskBEMT(1, radius=0.75, n_blades=3, rpm=2400.0)
    st = rotor.evaluate_disk_state(np.zeros((rotor.n_psi, rotor.n_r)))
    assert st["T"] > 100.0
    assert st["P"] > 1000.0
    assert 0.50 < st["FM"] < 0.90
    assert st["vi_disk_mean"] > 0.0


def test_vortex_ring_on_axis_analytical_biot_savart() -> None:
    # Exact on-axis formula (no core): vz(0, z) = gamma * R^2 / (2 * (R^2 + z^2)^(3/2))
    r_ring, gamma, z_val = 1.0, 2.0, 0.5
    vz_num, vr_num = vortex_ring_axial_radial_vel(np.array([1e-4]), np.array([z_val]), r_ring, gamma, r_core=1e-4)
    vz_exact = gamma * r_ring**2 / (2.0 * (r_ring**2 + z_val**2) ** 1.5)
    assert vz_num[0] == pytest.approx(vz_exact, rel=1e-3)
    assert abs(vr_num[0]) < 1e-3


def test_wake_far_field_decay_with_distance() -> None:
    pts_near = np.array([[0.0, 0.0, -0.5]])
    pts_far = np.array([[10.0, 0.0, -0.5]])
    w_near = skewed_wake_tube_induced_wz(np.zeros(3), 0.75, 10.0, pts_near)
    w_far = skewed_wake_tube_induced_wz(np.zeros(3), 0.75, 10.0, pts_far)
    assert w_near[0] > 5.0 * abs(w_far[0])


def test_coaxial_thrust_loss_and_secant_retrim_accuracy() -> None:
    untrimmed = solve_coupled_array(make_coaxial_pair(0.25), v_inf=0.0, trim_thrust=False)
    assert untrimmed["thrust_loss_pct"] > 5.0
    assert untrimmed["coupled_states"][1]["T"] < untrimmed["iso_states"][1]["T"]

    trimmed = solve_coupled_array(make_coaxial_pair(0.25), v_inf=0.0, trim_thrust=True)
    assert abs(trimmed["thrust_loss_pct"]) < 0.25
    assert 1.10 < trimmed["kappa_int"] < 1.45


def test_tandem_wake_skew_and_quad_monotonic_spacing() -> None:
    t_hov = solve_coupled_array(make_tandem_pair(1.15), v_inf=0.0, trim_thrust=True)
    t_fwd = solve_coupled_array(make_tandem_pair(1.15), v_inf=6.0, alpha_disk_deg=5.0, trim_thrust=True)
    assert t_fwd["coupled_states"][1]["P"] > t_hov["coupled_states"][1]["P"]

    q_close = solve_coupled_array(make_quad_array(1.05), v_inf=0.0, trim_thrust=True)
    q_wide = solve_coupled_array(make_quad_array(2.20), v_inf=0.0, trim_thrust=True)
    assert q_close["aif_pct"] > q_wide["aif_pct"]
