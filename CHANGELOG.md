# Changelog

## [1.0.0] - 2026-12-14

### Added
- Modular `multiprop_aero` Python package (`pyproject.toml`, `multiprop-aero` CLI, and reproducible benchmark runner).
- `vortex_wake.py`: Complete elliptic-integral (`ellipk`/`ellipe`) Biot–Savart circular vortex-ring solver with Vatistas core regularization, Rankine–Froude contraction ($R \to R/\sqrt{2}$), Glauert wake skew, and co-planar tip-fountain envelope.
- `bemt.py`: Vectorized 2D $(N_\psi \times N_r)$ BEMT disk with Prandtl tip/hub loss, post-stall airfoil blending, steady hub moments $(M_x, M_y)$, and unsteady $N_b\text{P}$ hub torque ripple.
- `multi_rotor.py`: Damped Picard multi-rotor coupling with secant collective-pitch thrust re-trim and presets for coaxial, tandem, and quad-rotor arrays.
- Automated `pytest` verification suite and citation metadata (`CITATION.cff`, `.zenodo.json`, `AUTHORS.md`).
