#!/usr/bin/env python3
"""
test_multiprop_bem.py
Automated Unit and Regression Test Suite for Coupled Multi-Propeller BEM Engine.
"""

import os
import sys
import pytest
import numpy as np

# Add source_code to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "source_code")))
from multiprop_bem import AirfoilPolar, PropellerRotor, MultiPropellerSystem

def test_airfoil_polar():
    """Verify section lift and drag properties in linear and stall regimes."""
    polar = AirfoilPolar()
    alpha_attached = np.radians(np.array([0.0, 4.0, 8.0]))
    cl, cd = polar.evaluate(alpha_attached)
    assert np.all(cl > 0.0)
    assert np.all(cd > 0.0)
    assert cl[2] > cl[1] > cl[0]

def test_isolated_bem_convergence():
    """Verify isolated rotor BEM solver produces physically consistent hover metrics."""
    r = PropellerRotor(rotor_id=1, radius=0.9, rpm=2200.0)
    t, p, fm = r.solve_isolated_bem(v_inf=0.0)
    
    assert t > 800.0, f"Expected thrust > 800 N, got {t}"
    assert p > 10000.0, f"Expected power > 10 kW, got {p}"
    assert 0.50 <= fm <= 0.85, f"Expected Figure of Merit in [0.5, 0.85], got {fm}"
    assert len(r.v_induced_isolated) == r.num_nodes
    assert np.all(r.v_induced_isolated > 0.0)

def test_side_by_side_interference():
    """Verify coupled side-by-side rotor interaction shows monotonic decay with separation."""
    r = 0.9
    # Close separation y/D = 1.05
    sep_close = 1.05 * (2.0 * r)
    r1_c = PropellerRotor(1, radius=r, position=(0.0, -sep_close/2.0, 0.0))
    r2_c = PropellerRotor(2, radius=r, position=(0.0,  sep_close/2.0, 0.0))
    sys_close = MultiPropellerSystem([r1_c, r2_c])
    res_close = sys_close.solve_coupled_system()
    
    # Far separation y/D = 2.0
    sep_far = 2.0 * (2.0 * r)
    r1_f = PropellerRotor(1, radius=r, position=(0.0, -sep_far/2.0, 0.0))
    r2_f = PropellerRotor(2, radius=r, position=(0.0,  sep_far/2.0, 0.0))
    sys_far = MultiPropellerSystem([r1_f, r2_f])
    res_far = sys_far.solve_coupled_system()
    
    assert res_close["converged"]
    assert res_far["converged"]
    assert res_close["thrust_loss_percent"] > res_far["thrust_loss_percent"]
    assert res_close["aif_percent"] > res_far["aif_percent"]
    assert res_close["thrust_loss_percent"] > 2.0, f"Expected > 2% thrust loss at y/D=1.05, got {res_close['thrust_loss_percent']}"

def test_coaxial_power_penalty():
    """Verify lower coaxial rotor suffers severe power penalty from slipstream ingestion."""
    r = 0.9
    sep_z = 0.25 * (2.0 * r)
    r_up = PropellerRotor(1, radius=r, position=(0.0, 0.0, 0.0))
    r_low = PropellerRotor(2, radius=r, position=(0.0, 0.0, -sep_z))
    
    sys_coax = MultiPropellerSystem([r_up, r_low])
    res = sys_coax.solve_coupled_system()
    
    p_iso = r_up.power_isolated
    p_low = res["rotor_trimmed_powers"][1]
    power_pen_pct = ((p_low - p_iso) / p_iso) * 100.0
    
    assert res["converged"]
    assert power_pen_pct > 15.0, f"Expected lower rotor penalty > 15%, got {power_pen_pct:.1f}%"
