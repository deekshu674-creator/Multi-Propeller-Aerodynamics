# Verification and Validation Matrix

| Level | Status | Evidence |
| :--- | :---: | :--- |
| **A. Code Correctness** | **Verified** | Installable `multiprop_aero` package; `pytest` passes **5/5 tests**; CLI executes and generates JSON/PNG artifacts. |
| **B. Numerical Verification** | **Verified** | Exact on-axis Biot–Savart analytical check ($<0.1\%$ error); far-field wake decay; damped Picard convergence to $<10^{-4}$ relative inflow residual; secant thrust re-trim error $<0.25\%$. |
| **C. Physical Verification** | **Verified** | Coaxial lower-rotor thrust loss when untrimmed; forward-flight tandem wake-skew ingestion peak on aft rotor; monotonic quad-rotor AIF decrease with rotor spacing $s/D$. |
| **D. Experimental / Literature Comparison** | **Partial (Hover Coaxial)** | Trimmed coaxial interference factor $\kappa_{\text{int}}$ is plotted directly against the published Leishman & Syal (2008) hover benchmark band ($\kappa_{\text{int}} \approx 1.20\text{–}1.28$; at $z/D=0.25$, present solver predicts $\kappa_{\text{int}} = 1.343$ incl. tip-vortex core & finite-hub loss). |
