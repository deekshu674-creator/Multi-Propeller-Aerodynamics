# Mathematical Methodology — Multi-Propeller BEMT & Skewed Vortex-Ring Wake

## 1. Closed-Form Elliptic-Integral Biot–Savart Vortex Ring

For a circular vortex ring of radius $R$, circulation $\Gamma$, and Vatistas-regularized core radius $r_c$, the induced axial ($v_z$) and radial ($v_r$) velocities at evaluation point $(r, z)$ are given in terms of complete elliptic integrals of the first and second kind $K(m), E(m)$:

$$a^2 = (R + r)^2 + z^2 + r_c^2, \qquad b^2 = (R - r)^2 + z^2 + r_c^2, \qquad m = \frac{4Rr}{a^2}$$

$$v_z = \frac{\Gamma}{2\pi a}\left[K(m) + \frac{R^2 - r^2 - z^2}{b^2} E(m)\right], \qquad v_r = \frac{\Gamma}{2\pi a}\frac{z}{r}\left[-K(m) + \frac{R^2 + r^2 + z^2}{b^2} E(m)\right]$$

## 2. Contracting Skewed Vortex-Ring Tube

The semi-infinite wake is discretized with 42 stretched rings over $\zeta_w \in [0, 7R]$ with sheet strength $\gamma_w = 2 \bar{v}_i$, exact Rankine–Froude contraction $R_w(\zeta_w) = R\left(\frac{1}{\sqrt{2}} + (1 - \frac{1}{\sqrt{2}})e^{-1.45\zeta_w/R}\right)$, and Glauert wake skew angle:

$$\chi = \arctan\!\left(\frac{V_\infty \cos\alpha_d}{V_\infty \sin\alpha_d + \bar{v}_i}\right)$$

## 3. 2D $(N_\psi \times N_r)$ BEMT & Coupled Picard Iteration

Each rotor disk evaluates Prandtl tip/hub loss $F = F_{\text{tip}} F_{\text{hub}}$ and solves local axial inflow $v_{i,\text{self}}(\psi, r)$ under external downwash $w_z^{\text{ext}}(\psi, r)$ via damped fixed-point updates. Mutual interactions across an $N$-rotor array converge via damped Picard iteration ($\omega = 0.42$), with optional per-rotor secant collective-pitch trim enforcing $T_k = T_{\text{iso},k}$.
