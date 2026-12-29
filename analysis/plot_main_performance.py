#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 5 from experiments/tables/paper_table8_comparison.csv.

Error bars are drawn for values with a `mean±std` entry (five independent runs);
deterministic baselines have zero standard deviation and therefore no visible
error bar.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import common  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 1.2,
    "hatch.linewidth": 0.8,
})
C1 = "#4d4d4d"
C2 = "#c9c9c9"
DATASETS = ["BATADAL", "HAI", "SWaT"]
# Order and display labels used in Figure 5 (left to right).
DISPLAY = [
    ("SIMPLE", "SIMPLE"), ("GeCo", "GeCo"), ("GDN", "GDN"),
    ("iTransformer", "iTransformer"), ("PCGAT", "PCGAT"),
    ("Invariant Rules", "Invariant Rules"), ("LSTM-AE+OCSVM", "LSTM-AE"),
    ("GMM-Lime", "GMM-Lime"), ("DecouplePhy", "DecouplePhy"),
]


def parse(value: str):
    value = value.strip()
    if "±" in value:
        m, s = value.split("±", 1)
        return float(m), float(s)
    return float(value), None


def read_table(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["method"]] = r
    f1, eta, f1err, etaerr = {}, {}, {}, {}
    for ds in DATASETS:
        f1[ds], eta[ds], f1err[ds], etaerr[ds] = [], [], [], []
        for method, _label in DISPLAY:
            if method not in rows:
                raise SystemExit(f"method {method!r} missing from {path}")
            m, s = parse(rows[method][f"{ds}_F1"])
            f1[ds].append(m); f1err[ds].append(s)
            m, s = parse(rows[method][f"{ds}_eTaF1"])
            eta[ds].append(m); etaerr[ds].append(s)
    return f1, eta, f1err, etaerr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(common.TABLES_DIR / "paper_table8_comparison.csv"))
    ap.add_argument("--out", default=str(common.FIGURES_DIR / "Figure5.pdf"))
    args = ap.parse_args()
    f1, eta, f1err, etaerr = read_table(Path(args.table))
    models = [label for _, label in DISPLAY]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.45), sharey=True)
    x = np.arange(len(models))
    w = 0.38
    for i, ds in enumerate(DATASETS):
        ax = axes[i]
        ef = [v if v is not None else 0 for v in f1err[ds]]
        ee = [v if v is not None else 0 for v in etaerr[ds]]
        b1 = ax.bar(x - w / 2, f1[ds], w, color=C1, edgecolor="black", linewidth=0.7,
                    label="F1", yerr=ef, capsize=2, error_kw={"elinewidth": 0.9, "ecolor": "black"})
        b2 = ax.bar(x + w / 2, eta[ds], w, color=C2, edgecolor="black", linewidth=0.7,
                    label="eTaF1", yerr=ee, capsize=2, error_kw={"elinewidth": 0.9, "ecolor": "black"})
        b1[-1].set_hatch("////")
        b2[-1].set_hatch("....")
        ax.set_title(f"({chr(97 + i)}) {ds}", fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=38, ha="right", rotation_mode="anchor", fontsize=8.8)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Detection score (%)")
    fig.text(0.5, 0.025, "Method", ha="center", va="center", fontsize=11)

    p1 = mpatches.Patch(facecolor=C1, edgecolor="black", linewidth=0.7, label="F1 (compared methods)")
    p2 = mpatches.Patch(facecolor=C1, edgecolor="black", linewidth=1.2, hatch="////", label="DecouplePhy (F1)")
    p3 = mpatches.Patch(facecolor=C2, edgecolor="black", linewidth=0.7, label="eTaF1 (compared methods)")
    p4 = mpatches.Patch(facecolor=C2, edgecolor="black", linewidth=1.2, hatch="....", label="DecouplePhy (eTaF1)")
    fig.legend(handles=[p1, p2, p3, p4], loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=10)
    fig.subplots_adjust(top=0.82, bottom=0.23, left=0.075, right=0.985, wspace=0.12)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=1000, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
