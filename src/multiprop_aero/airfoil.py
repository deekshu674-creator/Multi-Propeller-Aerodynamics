"""Sectional blade airfoil lift and drag polar model with post-stall blending."""

from __future__ import annotations

import math

import numpy as np


def airfoil_polar(alpha_rad: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate sectional lift and drag coefficients across attached and post-stall angles of attack."""
    a = np.asarray(alpha_rad, dtype=float)
    a_stall = math.radians(14.5)
    cl0, cla, cd0, kd = 0.24, 5.85, 0.0115, 0.032
    cl = np.where(
        np.abs(a) <= a_stall,
        cl0 + cla * a,
        (cl0 + cla * np.sign(a) * a_stall) * np.cos(a - np.sign(a) * a_stall),
    )
    cd = np.where(
        np.abs(a) <= a_stall,
        cd0 + kd * (a - 0.04) ** 2,
        cd0 + 1.15 * np.sin(a) ** 2,
    )
    return cl, cd
