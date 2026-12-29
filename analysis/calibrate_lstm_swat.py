#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calibrate LSTM-AE SWaT alarms at a test-segment score quantile and evaluate.

This reproduces the calibrated LSTM-AE SWaT row of Table 8 (5 seeds, q=0.93):
the score threshold is the q-quantile of all live test scores, then `ipal-evaluate`
is run on the re-thresholded state stream. Requires the per-state `.state.gz`
outputs (excluded from the lightweight artifact archive; regenerate them with
`scripts/run_ids_seed.py`).

Example:
  python analysis/calibrate_lstm_swat.py \
      --runs-root /path/to/experiments/runs \
      --attacks datasets/SWaT/attacks.json \
      --quantile 0.93 \
      --out experiments/tables/lstm_swat_calibrated_5seed.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def state_path(runs_root: Path, tag: str, seed: int) -> Path:
    return runs_root / tag / "SWaT" / f"seed{seed}" / "SWaT.state.gz"


def calibrate_one(path: Path, attacks: Path, quantile: float) -> dict:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    scores = []
    for r in rows:
        s = 0.0
        for k, v in r.get("scores", {}).items():
            if k != "Any":
                s = float(v)
                break
        scores.append(s)
    threshold = float(np.quantile(scores, quantile))
    tmp = tempfile.NamedTemporaryFile(suffix=".state.gz", delete=False).name
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for r, s in zip(rows, scores):
                alarm = bool(s > threshold)
                r["ids"] = alarm
                for k in list(r.get("alerts", {}).keys()):
                    r["alerts"][k] = alarm
                out.write(json.dumps(r) + "\n")
        result = tmp + ".json"
        subprocess.run(["ipal-evaluate", "--attacks", str(attacks), "--output", result, tmp],
                       check=True, stdout=subprocess.DEVNULL)
        j = json.loads(Path(result).read_text(encoding="utf-8"))
        return {
            "threshold": round(threshold, 6),
            "Precision": j["Precision"],
            "Recall": j["Recall"],
            "F1": j["F1"],
            "eTaP": j["eTaP"],
            "eTaR": j["eTaR"],
            "eTaF1": j["eTaF1"],
            "Scenario-Recall": j.get("Detected-Scenarios-Percent", j.get("Scenario-Recall")),
        }
    finally:
        for p in (tmp, tmp + ".json"):
            if os.path.exists(p):
                os.unlink(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(REPO / "experiments" / "runs"),
                    help="root containing lstm_swat_test/SWaT/seed1 and lstm5/SWaT/seed2..5")
    ap.add_argument("--attacks", default=str(REPO / "datasets" / "SWaT" / "attacks.json"))
    ap.add_argument("--quantile", type=float, default=0.93)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--out", default=str(REPO / "experiments" / "tables" / "lstm_swat_calibrated_5seed.csv"))
    args = ap.parse_args()
    runs = Path(args.runs_root)
    attacks = Path(args.attacks)
    if not attacks.exists():
        raise SystemExit(f"attacks file not found: {attacks}")
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        tag = "lstm_swat_test" if seed == 1 else "lstm5"
        p = state_path(runs, tag, seed)
        if not p.exists():
            raise SystemExit(f"missing state output: {p}")
        m = calibrate_one(p, attacks, args.quantile)
        m.update({"seed": seed, "tag": tag, "quantile": args.quantile})
        rows.append(m)
        print(f"seed{seed} q={args.quantile} F1={m['F1']*100:.2f} eTaF1={m['eTaF1']*100:.2f}", flush=True)
    fields = ["seed", "tag", "quantile", "threshold", "Precision", "Recall", "F1", "eTaP", "eTaR", "eTaF1", "Scenario-Recall"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print("wrote", out)


if __name__ == "__main__":
    main()
