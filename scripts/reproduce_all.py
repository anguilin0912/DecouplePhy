#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the full offline reproduction pipeline (tables -> figures -> checks).

Equivalent to `make all`, but works on any platform without GNU make:

    python scripts/reproduce_all.py
    python scripts/reproduce_all.py --skip-figures
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STEPS = [
    ("tables", [sys.executable, "scripts/build_paper_tables.py"]),
    ("tables", [sys.executable, "scripts/build_sensitivity_tables.py"]),
    ("tables", [sys.executable, "scripts/build_repeat_summary.py"]),
    ("figures", [sys.executable, "analysis/plot_main_performance.py"]),
    ("figures", [sys.executable, "analysis/plot_ablation_study.py"]),
    ("verify", [sys.executable, "scripts/verify_release.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figures", action="store_true", help="skip Figure 5/6 regeneration")
    args = ap.parse_args()
    for kind, cmd in STEPS:
        if args.skip_figures and kind == "figures":
            continue
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=REPO, check=True)
    print("reproduction pipeline finished")


if __name__ == "__main__":
    main()
