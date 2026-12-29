#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate every archived metrics.json into all_metrics.csv.

Usage:
    python scripts/summarize_results.py [--out experiments/tables/all_metrics.csv]

`build_paper_tables.py` calls the same helper, so both entry points produce
identical output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(common.TABLES_DIR / "all_metrics.csv"))
    args = ap.parse_args()
    n = common.write_all_metrics(Path(args.out))
    print(f"wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()
