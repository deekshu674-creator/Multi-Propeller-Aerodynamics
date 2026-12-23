# Multi-Propeller-Aerodynamics

**2D Azimuthal–Radial BEMT & Elliptic-Integral Biot–Savart Contracting Skewed Vortex-Ring Wake Solver for eVTOL & Distributed Electric Propulsion (DEP)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6354--6872-A6CE39.svg)](https://orcid.org/0009-0009-6354-6872)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559796.svg)](https://doi.org/10.5281/zenodo.25559796)

A mid-fidelity rotor aeromechanics framework coupling vectorized $(N_\psi \times N_r)$ Blade Element Momentum Theory (BEMT) disks with closed-form complete elliptic-integral Biot–Savart contracting skewed vortex-ring wakes, co-planar tip-fountain recirculation, damped Picard multi-rotor iteration, and secant collective-pitch thrust re-trim.

---

## Engineering Problem & Governing Equations

Multi-rotor eVTOL and DEP aircraft experience severe aerodynamic interference across coaxial, tandem, and closely spaced quad/octa arrays. Isolated BEMT ignores rotor-to-rotor downwash ingestion, leading to under-predicted hover power ($\kappa_{\text{int}} > 1$), asymmetric hub moments ($M_x, M_y$), and unsteady $N_b\text{P}$ torque ripple.

- **Biot–Savart Vortex-Ring Induction:**
  $$v_z = \frac{\Gamma}{2\pi a}\left[K(m) + \frac{R^2 - r^2 - z^2}{b^2} E(m)\right], \qquad m = \frac{4Rr}{(R+r)^2 + z^2 + r_c^2}$$
- **Rankine–Froude Contraction & Glauert Wake Skew:**
  $$R_w(\zeta_w) = R\left(\frac{1}{\sqrt{2}} + \left(1-\frac{1}{\sqrt{2}}\right)e^{-1.45\zeta_w/R}\right), \qquad \chi = \arctan\!\left(\frac{V_\infty \cos\alpha_d}{V_\infty \sin\alpha_d + \bar{v}_i}\right)$$

---

## Software Architecture

```mermaid
flowchart LR
    A["Array Geometry & RPM<br/>(coaxial / tandem / quad)"] --> B["Isolated 2D BEMT<br/>(bemt.py)"]
    B --> C["42-Ring Elliptic-Integral<br/>Skewed Wake (vortex_wake.py)"]
    C --> D["Damped Picard Coupling +<br/>Secant Thrust Trim (multi_rotor.py)"]
    D --> E["Hub Moments, 3P Torque &<br/>AIF / kappa_int Outputs"]
```

---

## Installation & Quick Start

```bash
git clone https://github.com/deekshu674-creator/Multi-Propeller-Aerodynamics.git
cd Multi-Propeller-Aerodynamics
pip install -e ".[dev]"

pytest -v
multiprop-aero --output-dir results
```

---

## Representative Computational Results

Generated directly by `multiprop-aero --output-dir results`:
- **Coaxial Hover ($z/D = 0.25$, thrust-trimmed):** $\kappa_{\text{int}} = 1.343$ ($\text{AIF} = +34.27\%$, converged in 17 Picard iterations)
- **Quad-Rotor Hover ($s/D = 1.15$, thrust-trimmed):** $\kappa_{\text{int}} = 1.009$ ($\text{AIF} = +0.87\%$, converged in 9 Picard iterations)

![Coaxial Interference Sweep](results/figures/coaxial_interference_sweep.png)
![Tandem Transition and Quad Spacing](results/figures/tandem_and_quad_interference.png)
![Unsteady Torque Ripple and Picard Convergence](results/figures/unsteady_torque_and_picard_convergence.png)

---

## Scientific Verification & Validation

| Level | Status | Summary |
| :--- | :---: | :--- |
| **A. Code Correctness** | Verified | Installable package; `pytest` passes **5/5 tests**. |
| **B. Numerical Verification** | Verified | Analytical on-axis Biot–Savart check; far-field decay; Picard convergence $<10^{-4}$; secant trim error $<0.25\%$. |
| **C. Physical Verification** | Verified | Coaxial lower-rotor deficit, tandem wake-skew ingestion peak, monotonic spacing AIF decay. |
| **D. Experimental Validation** | Partial | Compared against published Leishman & Syal (2008) coaxial hover interference band. |

---

## Limitations

- Uses a prescribed Rankine–Froude contracting wake tube rather than a fully deformable free-vortex wake or URANS CFD.
- Co-planar fountain recirculation uses a semi-empirical decay envelope calibrated for close tip clearances.

---

## How to Cite This Software

If you use this software in academic research, engineering analysis, publications or derivative computational studies, please acknowledge the original software and cite the appropriate version.

- **APA Citation:**  
  Deekshit, M. S. (2026). *Multi-Propeller-Aerodynamics: 2D BEMT and Elliptic-Integral Contracting Skewed Vortex-Ring Wake Solver for eVTOL/DEP Arrays* (Version 1.0.0) [Computer software]. GitHub. https://github.com/deekshu674-creator/Multi-Propeller-Aerodynamics (ORCID: https://orcid.org/0009-0009-6354-6872)

- **BibTeX:**
```bibtex
@software{Deekshit2026_MultiProp,
  author  = {Deekshit, M Sai},
  title   = {{Multi-Propeller-Aerodynamics}: 2D {BEMT} and Elliptic-Integral Contracting Skewed Vortex-Ring Wake Solver for {eVTOL/DEP} Arrays},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/deekshu674-creator/Multi-Propeller-Aerodynamics},
  orcid   = {https://orcid.org/0009-0009-6354-6872},
  license = {MIT}
}
```

## Research Applications and External Acknowledgements

No external research applications have been registered yet. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for optional reporting instructions.

## References

1. Leishman, J. G., & Syal, M. (2008). *Figure of merit definition for coaxial rotors.* Journal of the American Helicopter Society, 53(3), 290–300.
2. Leishman, J. G. (2006). *Principles of Helicopter Aerodynamics* (2nd ed.). Cambridge University Press.
