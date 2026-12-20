"""Command-line interface for Multi-Propeller-Aerodynamics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .multi_rotor import make_coaxial_pair, make_quad_array, solve_coupled_array
from .plotting import generate_benchmark_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D BEMT & Elliptic-Integral Contracting Skewed Vortex-Ring Wake Multi-Propeller Solver"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    coax = solve_coupled_array(make_coaxial_pair(0.25), v_inf=0.0, trim_thrust=True)
    quad = solve_coupled_array(make_quad_array(1.15), v_inf=0.0, trim_thrust=True)

    summary = {
        "coaxial_z025_trimmed": {
            "kappa_int": coax["kappa_int"],
            "aif_pct": coax["aif_pct"],
            "iters": coax["iters"],
        },
        "quad_s115_trimmed": {
            "kappa_int": quad["kappa_int"],
            "aif_pct": quad["aif_pct"],
            "iters": quad["iters"],
        },
    }
    if not args.no_figures:
        summary["sweeps"] = generate_benchmark_figures(args.output_dir / "figures")

    out_json = args.output_dir / "multiprop_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Coaxial (z/D=0.25, trimmed): kappa_int = {coax['kappa_int']:.3f}, AIF = {coax['aif_pct']:.2f}% ({coax['iters']} iters)"
    )
    print(
        f"Quad    (s/D=1.15, trimmed): kappa_int = {quad['kappa_int']:.3f}, AIF = {quad['aif_pct']:.2f}% ({quad['iters']} iters)"
    )
    print(f"Saved summary -> {out_json}")


if __name__ == "__main__":
    main()
