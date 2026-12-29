#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the DecouplePhy reproducibility scripts.

All paths are resolved relative to the repository root, so the scripts work
from any current directory after checkout.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO / "experiments" / "artifacts" / "runs"
TABLES_DIR = REPO / "experiments" / "tables"
FIGURES_DIR = REPO / "experiments" / "figures"

METRIC_KEYS = [
    "Precision", "Recall", "F1", "eTaP", "eTaR", "eTaF1", "Scenario-Recall",
]
TABLE_METRICS = [
    ("Prec", "Precision"), ("Rec", "Recall"), ("F1", "F1"), ("eTaP", "eTaP"),
    ("eTaR", "eTaR"), ("eTaF1", "eTaF1"), ("Scen", "Scenario-Recall"),
]
DATASETS = ["BATADAL", "HAI", "SWaT"]
SEEDS = [1, 2, 3, 4, 5]


def metric_path(tag: str, dataset: str, seed: int) -> Path:
    """Return the canonical metrics path for a run tag/dataset/seed."""
    # HAI seed1 of the main 5-run model was produced as a separate tag.
    if tag == "reps5" and dataset == "HAI" and seed == 1:
        p = RUNS_DIR / "testhai" / "HAI" / "seed1" / "metrics.json"
        return p if p.exists() else RUNS_DIR / "reps5" / "HAI" / "seed1" / "metrics.json"
    # LSTM-AE SWaT seed1 was produced as a separate tag.
    if tag == "lstm5" and dataset == "SWaT" and seed == 1:
        p = RUNS_DIR / "lstm_swat_test" / "SWaT" / "seed1" / "metrics.json"
        return p if p.exists() else RUNS_DIR / "lstm5" / "SWaT" / "seed1" / "metrics.json"
    if tag == "k0_single_5":
        return RUNS_DIR / "k0_single_5" / dataset / f"seed{seed}" / "metrics.json"
    return RUNS_DIR / tag / dataset / f"seed{seed}" / "metrics.json"


def load_metrics(tag: str, dataset: str, seed: int) -> dict | None:
    p = metric_path(tag, dataset, seed)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def group_metrics(tag: str, dataset: str, seeds=SEEDS) -> list[dict]:
    rows = []
    for s in seeds:
        j = load_metrics(tag, dataset, s)
        if j is not None:
            rows.append(j)
    return rows


def mean_std_percent(rows: list[dict], key: str):
    vals = [r[key] * 100.0 for r in rows if r.get(key) is not None]
    if not vals:
        return None
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(mean, 2), round(std, 2)


def pct(rows: list[dict], key: str):
    mean, std = mean_std_percent(rows, key)
    return f"{mean:.2f}±{std:.2f}"


def pct_mean(rows: list[dict], key: str):
    mean, _ = mean_std_percent(rows, key)
    return f"{mean:.2f}"


def iter_metrics():
    """Yield (tag, dataset, seed, path, metrics_dict) for every archived run."""
    for f in sorted(RUNS_DIR.glob("*/*/seed*/metrics.json")):
        parts = f.relative_to(RUNS_DIR).parts
        tag, dataset, seed = parts[0], parts[1], parts[2]
        yield tag, dataset, seed, f, json.loads(f.read_text(encoding="utf-8"))


def write_all_metrics(out_path: Path | None = None) -> int:
    """Write experiments/tables/all_metrics.csv and return row count."""
    out_path = Path(out_path) if out_path else TABLES_DIR / "all_metrics.csv"
    fields = ["tag", "dataset", "seed"] + METRIC_KEYS + ["train_seconds", "total_seconds", "metrics_path"]
    rows = []
    for tag, ds, seed, f, j in iter_metrics():
        row = {"tag": tag, "dataset": ds, "seed": seed}
        for k in METRIC_KEYS + ["train_seconds", "total_seconds"]:
            row[k] = j.get(k, "")
        row["metrics_path"] = str(f.relative_to(REPO)).replace("\\", "/")
        rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_seed_coverage(out_path: Path | None = None) -> None:
    """Write a compact markdown table of which runs exist for each tag/dataset."""
    out_path = Path(out_path) if out_path else TABLES_DIR / "seed_coverage.md"
    cov: dict[tuple[str, str], dict[str, set]] = {}
    for tag, ds, seed, _f, j in iter_metrics():
        cov.setdefault((tag, ds), {}).setdefault(seed, set()).add(j.get("F1"))
    lines = [
        "# Seed coverage",
        "",
        "Generated from every `metrics.json` under `experiments/artifacts/runs/`.",
        "",
        "| Tag | Dataset | Seeds (metrics present) | F1 (%) |",
        "|---|---|---|---|",
    ]
    for (tag, ds), seeds in sorted(cov.items()):
        seed_list = sorted(seeds, key=lambda s: int(s.replace("seed", "")))
        f1s = []
        for s in seed_list:
            vals = [v for v in seeds[s] if isinstance(v, float)]
            f1s.append(f"{s}:{vals[0] * 100:.2f}" if vals else s)
        lines.append(f"| {tag} | {ds} | {', '.join(seed_list)} | {', '.join(f1s)} |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
