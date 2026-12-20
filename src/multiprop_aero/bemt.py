"""2D radial-azimuthal Blade Element Momentum Theory (BEMT) rotor disk solver."""

from __future__ import annotations

import math

import numpy as np

from .airfoil import airfoil_polar


class RotorDiskBEMT:
    """Vectorized (n_psi x n_r) BEMT rotor disk with Prandtl tip/hub loss and unsteady N_bP hub loads."""

    def __init__(
        self,
        rotor_id: int,
        radius: float = 0.75,
        r_hub: float = 0.09,
        n_blades: int = 3,
        chord_root: float = 0.092,
        chord_tip: float = 0.048,
        twist_root_deg: float = 25.0,
        twist_tip_deg: float = 9.0,
        rpm: float = 2400.0,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        spin_dir: int = 1,
        n_r: int = 24,
        n_psi: int = 36,
    ) -> None:
        self.rotor_id = rotor_id
        self.R = radius
        self.r_hub = r_hub
        self.B = n_blades
        self.rpm = rpm
        self.omega = rpm * 2.0 * math.pi / 60.0
        self.v_tip = self.omega * self.R
        self.area = math.pi * self.R**2
        self.pos = np.array(position, dtype=float)
        self.spin_dir = spin_dir

        self.n_r = n_r
        self.n_psi = n_psi
        self.r = np.linspace(r_hub * 1.06, radius * 0.985, n_r)
        self.xi = self.r / radius
        self.psi = np.linspace(0.0, 2.0 * math.pi, n_psi, endpoint=False)
        self.dpsi = 2.0 * math.pi / n_psi

        self.chord = chord_root + (chord_tip - chord_root) * self.xi
        self.twist0 = np.radians(twist_root_deg + (twist_tip_deg - twist_root_deg) * self.xi)
        self.solidity = (self.B * float(np.mean(self.chord))) / (math.pi * self.R)

        psi_g, r_g = np.meshgrid(self.psi, self.r, indexing="ij")
        self.pts_grid = np.zeros((n_psi, n_r, 3), dtype=float)
        self.pts_grid[:, :, 0] = self.pos[0] + r_g * np.cos(psi_g)
        self.pts_grid[:, :, 1] = self.pos[1] + r_g * np.sin(psi_g)
        self.pts_grid[:, :, 2] = self.pos[2]
        self.pts_flat = self.pts_grid.reshape(-1, 3)

    def evaluate_disk_state(
        self,
        ext_wz_grid: np.ndarray,
        dtheta_coll_rad: float = 0.0,
        v_inf: float = 0.0,
        alpha_disk_rad: float = 0.0,
        rho: float = 1.225,
    ) -> dict:
        """Solve local radial-azimuthal self-induced inflow given external wake downwash."""
        v_ax_inf = v_inf * math.sin(alpha_disk_rad)
        v_ip_inf = v_inf * math.cos(alpha_disk_rad)

        psi_col = self.psi[:, None]
        r_row = self.r[None, :]
        chord_row = self.chord[None, :]
        theta_grid = self.twist0[None, :] + dtheta_coll_rad
        ut_grid = np.maximum(self.omega * r_row + self.spin_dir * v_ip_inf * np.sin(psi_col), 2.5)

        vi_self = np.full((self.n_psi, self.n_r), 8.5, dtype=float)
        for _ in range(38):
            up = np.maximum(v_ax_inf + ext_wz_grid + vi_self, 0.25)
            phi = np.arctan2(up, ut_grid)
            sin_phi = np.maximum(np.sin(phi), 1e-4)
            f_tip = (self.B / 2.0) * (self.R - r_row) / (r_row * sin_phi)
            f_hub = (self.B / 2.0) * (r_row - self.r_hub) / (r_row * sin_phi)
            f_loss = (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_tip, 0.0, 28.0)), -1.0, 1.0)) * (
                (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_hub, 0.0, 28.0)), -1.0, 1.0))
            )
            f_loss = np.clip(f_loss, 0.04, 1.0)

            alpha = theta_grid - phi
            cl, cd = airfoil_polar(alpha)
            cx = cl * np.cos(phi) - cd * np.sin(phi)
            w2 = up**2 + ut_grid**2
            dt_dr = 0.5 * rho * w2 * self.B * chord_row * cx
            vi_new = np.maximum(dt_dr, 0.0) / (4.0 * np.pi * r_row * rho * up * f_loss + 1e-6)
            vi_next = 0.42 * vi_new + 0.58 * vi_self
            if np.max(np.abs(vi_next - vi_self)) < 1e-4:
                vi_self = vi_next
                break
            vi_self = vi_next

        up = np.maximum(v_ax_inf + ext_wz_grid + vi_self, 0.15)
        phi = np.arctan2(up, ut_grid)
        alpha = theta_grid - phi
        cl, cd = airfoil_polar(alpha)
        cx = cl * np.cos(phi) - cd * np.sin(phi)
        cy = cl * np.sin(phi) + cd * np.cos(phi)
        w2 = up**2 + ut_grid**2

        fz_blade = 0.5 * rho * w2 * chord_row * cx
        fq_blade = 0.5 * rho * w2 * chord_row * cy * r_row

        t_1b_psi = np.trapezoid(fz_blade, self.r, axis=1)
        q_1b_psi = np.trapezoid(fq_blade, self.r, axis=1)

        stride = max(int(round(self.n_psi / self.B)), 1)
        t_hub_psi = sum(np.roll(t_1b_psi, m * stride) for m in range(self.B))
        q_hub_psi = sum(np.roll(q_1b_psi, m * stride) for m in range(self.B))

        t_mean = float(np.mean(t_hub_psi))
        q_mean = float(np.mean(q_hub_psi))
        p_mean = q_mean * self.omega

        r_fz_1b = np.trapezoid(fz_blade * r_row, self.r, axis=1)
        mx = float((self.B / (2.0 * np.pi)) * np.sum(r_fz_1b * np.sin(self.psi)) * self.dpsi)
        my = float(-(self.B / (2.0 * np.pi)) * np.sum(r_fz_1b * np.cos(self.psi)) * self.dpsi)

        ct = t_mean / (rho * self.area * self.v_tip**2)
        cp = p_mean / (rho * self.area * self.v_tip**3)
        fm = (ct**1.5) / (math.sqrt(2.0) * max(cp, 1e-9))

        vi_disk_mean = float(
            np.trapezoid(np.mean(vi_self, axis=0) * self.r, self.r) / (0.5 * (self.r[-1] ** 2 - self.r[0] ** 2))
        )

        return {
            "T": t_mean,
            "Q": q_mean,
            "P": p_mean,
            "CT": ct,
            "CP": cp,
            "FM": fm,
            "Mx": mx,
            "My": my,
            "vi_disk_mean": vi_disk_mean,
            "vi_tot_grid": ext_wz_grid + vi_self,
            "ext_wz_grid": ext_wz_grid,
            "T_hub_psi": t_hub_psi,
            "Q_hub_psi": q_hub_psi,
            "dtheta_deg": math.degrees(dtheta_coll_rad),
        }
