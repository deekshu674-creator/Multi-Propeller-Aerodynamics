"""Multi-Propeller-Aerodynamics: 2D BEMT & Elliptic-Integral Skewed Vortex-Ring Wake Solver."""

from .airfoil import airfoil_polar
from .bemt import RotorDiskBEMT
from .multi_rotor import make_coaxial_pair, make_quad_array, make_tandem_pair, solve_coupled_array
from .vortex_wake import skewed_wake_tube_induced_wz, vortex_ring_axial_radial_vel

__version__ = "1.0.0"
__author__ = "M Sai Deekshit"

__all__ = [
    "airfoil_polar",
    "vortex_ring_axial_radial_vel",
    "skewed_wake_tube_induced_wz",
    "RotorDiskBEMT",
    "solve_coupled_array",
    "make_coaxial_pair",
    "make_tandem_pair",
    "make_quad_array",
]
