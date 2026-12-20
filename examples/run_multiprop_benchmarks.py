#!/usr/bin/env python3
"""Reproducible multi-propeller BEMT & vortex-wake benchmark runner."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from multiprop_aero.cli import main


if __name__ == "__main__":
    main()
