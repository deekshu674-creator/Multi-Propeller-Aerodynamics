"""Self-contained visualization module for multi-propeller BEMT and skewed vortex-ring wake benchmarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .multi_rotor import make_coaxial_pair, make_quad_array, make_tandem_pair, solve_coupled_array

PALETTE = {"blue": "#004488", "red": "#BB5566", "green": "#009988", "orange": "#EE7733", "gold": "#DDAA33"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "figure.dpi": 200,
            "savefig.dpi": 300,
        }
    )


def generate_benchmark_figures(output_dir: str | Path) -> dict:
    """Run coaxial, tandem wake-skew, and quad-rotor DEP sweeps and save genuine PNG plots."""
    _style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Coaxial separation sweep (hover, trim_thrust=True) vs Leishman-Syal analytical bounds (kappa ~ 1.22..1.28)
    z_grid = np.array([0.15, 0.25, 0.35, 0.50, 0.75, 1.00, 1.50])
    coax_kappa = []
    coax_loss = []
    for zd in z_grid:
        res_t = solve_coupled_array(make_coaxial_pair(float(zd)), v_inf=0.0, trim_thrust=True)
        res_u = solve_coupled_array(make_coaxial_pair(float(zd)), v_inf=0.0, trim_thrust=False)
        coax_kappa.append(res_t["kappa_int"])
        coax_loss.append(res_u["thrust_loss_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax1.plot(z_grid, coax_kappa, "o-", color=PALETTE["blue"], lw=1.8, label="Present BEMT + Vortex-Ring Tube")
    ax1.axhspan(1.20, 1.28, color=PALETTE["gold"], alpha=0.22, label="Leishman & Syal (2008) Hover Range")
    ax1.set_xlabel("Axial Separation z/D")
    ax1.set_ylabel("Induced Power Interference Factor kappa_int")
    ax1.set_title("(a) Coaxial Hover Power Factor (Trimmed)", fontweight="bold")
    ax1.legend(fontsize=7.6)

    ax2.plot(z_grid, coax_loss, "s--", color=PALETTE["red"], lw=1.7, label="Untrimmed Thrust Loss (%)")
    ax2.set_xlabel("Axial Separation z/D")
    ax2.set_ylabel("Total Thrust Loss (%)")
    ax2.set_title("(b) Coaxial Untrimmed Thrust Deficit", fontweight="bold")
    ax2.legend(fontsize=7.6)
    fig.tight_layout()
    fig.savefig(out / "coaxial_interference_sweep.png")
    plt.close(fig)

    # 2. Tandem forward-flight transition wake-skew sweep (aft rotor ingestion peak)
    v_grid = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 22.0])
    aft_aif = []
    fore_aif = []
    for v_inf in v_grid:
        res = solve_coupled_array(make_tandem_pair(1.15), v_inf=float(v_inf), alpha_disk_deg=5.0, trim_thrust=True)
        fore_aif.append(100.0 * (res["coupled_states"][0]["P"] - res["iso_states"][0]["P"]) / res["iso_states"][0]["P"])
        aft_aif.append(100.0 * (res["coupled_states"][1]["P"] - res["iso_states"][1]["P"]) / res["iso_states"][1]["P"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax1.plot(v_grid, aft_aif, "o-", color=PALETTE["red"], lw=1.8, label="Aft Rotor (Downstream)")
    ax1.plot(v_grid, fore_aif, "s--", color=PALETTE["blue"], lw=1.6, label="Fore Rotor (Upstream)")
    ax1.set_xlabel("Forward Airspeed V_inf (m/s)")
    ax1.set_ylabel("Aerodynamic Interference Factor AIF (%)")
    ax1.set_title("(a) Tandem Transition Wake-Skew Sweep", fontweight="bold")
    ax1.legend(fontsize=7.6)

    # Quad-rotor spacing sweep + Picard convergence
    sp_grid = np.array([1.05, 1.15, 1.30, 1.50, 1.80, 2.20])
    quad_aif = []
    res_q_nom = None
    for sp in sp_grid:
        rq = solve_coupled_array(make_quad_array(float(sp)), v_inf=0.0, trim_thrust=True)
        quad_aif.append(rq["aif_pct"])
        if abs(sp - 1.15) < 1e-6:
            res_q_nom = rq
    ax2.plot(sp_grid, quad_aif, "^-", color=PALETTE["green"], lw=1.8, label="Quad-Rotor Array (Trimmed)")
    ax2.set_xlabel("Tip-to-Tip Centerline Spacing s/D")
    ax2.set_ylabel("Array AIF (%)")
    ax2.set_title("(b) Quad-Rotor Hover Interference vs. Spacing", fontweight="bold")
    ax2.legend(fontsize=7.6)
    fig.tight_layout()
    fig.savefig(out / "tandem_and_quad_interference.png")
    plt.close(fig)

    # 3. Unsteady hub torque ripple & inflow footprint on aft tandem rotor at V_inf=6 m/s
    res_t6 = solve_coupled_array(make_tandem_pair(1.15), v_inf=6.0, alpha_disk_deg=5.0, trim_thrust=True)
    aft_st = res_t6["coupled_states"][1]
    psi_deg = np.degrees(make_tandem_pair(1.15)[1].psi)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax1.plot(psi_deg, aft_st["Q_hub_psi"], "-", color=PALETTE["orange"], lw=1.8, label="Aft Rotor Q(psi)")
    ax1.axhline(aft_st["Q"], color="black", ls=":", lw=1.0, label=f"Mean Q = {aft_st['Q']:.1f} N-m")
    ax1.set_xlabel("Rotor Azimuth psi (deg)")
    ax1.set_ylabel("Instantaneous Hub Torque (N-m)")
    ax1.set_title("(a) 3-Blade Unsteady 3P Hub Torque Ripple", fontweight="bold")
    ax1.legend(fontsize=7.6)

    if res_q_nom is not None:
        ax2.semilogy(range(1, len(res_q_nom["residuals"]) + 1), res_q_nom["residuals"], "o-", color=PALETTE["blue"], lw=1.7)
    ax2.set_xlabel("Picard Coupling Iteration")
    ax2.set_ylabel("Relative Inflow Residual")
    ax2.set_title("(b) Damped Picard Convergence (Quad, s/D=1.15)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "unsteady_torque_and_picard_convergence.png")
    plt.close(fig)

    return {
        "coaxial_z_over_d": z_grid.tolist(),
        "coaxial_kappa_int_trimmed": [float(x) for x in coax_kappa],
        "coaxial_untrimmed_thrust_loss_pct": [float(x) for x in coax_loss],
        "tandem_v_inf_ms": v_grid.tolist(),
        "tandem_aft_aif_pct": [float(x) for x in aft_aif],
        "quad_spacing_over_d": sp_grid.tolist(),
        "quad_aif_pct": [float(x) for x in quad_aif],
    }
