#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 6 from experiments/tables/paper_table9_ablation.csv (5-run mean±std)."""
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
VARIANTS = [
    ("完整模型", "Full model"),
    ("仅物理轨道", "Physical only"),
    ("仅残差Transformer告警", "Residual-only alarm"),
    ("关闭瞬态宽容边界", "No transient boundary"),
]


def parse(value: str):
    m, s = value.split("±", 1)
    return float(m), float(s)


def read_table(path: Path):
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["variant"]] = r
    f1a, etaa, f1e, etae = {}, {}, {}, {}
    for ds in DATASETS:
        f1a[ds], etaa[ds], f1e[ds], etae[ds] = [], [], [], []
        for variant, _label in VARIANTS:
            if variant not in rows:
                raise SystemExit(f"variant {variant!r} missing from {path}")
            m, s = parse(rows[variant][f"{ds}_F1"])
            f1a[ds].append(m); f1e[ds].append(s)
            m, s = parse(rows[variant][f"{ds}_eTaF1"])
            etaa[ds].append(m); etae[ds].append(s)
    return f1a, etaa, f1e, etae


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(common.TABLES_DIR / "paper_table9_ablation.csv"))
    ap.add_argument("--out", default=str(common.FIGURES_DIR / "Figure6.pdf"))
    args = ap.parse_args()
    f1a, etaa, f1e, etae = read_table(Path(args.table))
    variants = [label for _, label in VARIANTS]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.2), sharex=True)
    y = np.arange(len(variants))
    h = 0.34
    for i, ds in enumerate(DATASETS):
        ax = axes[i]
        b1 = ax.barh(y - h / 2, f1a[ds], h, color=C1, edgecolor="black", linewidth=0.7,
                     xerr=f1e[ds], capsize=2, error_kw={"elinewidth": 0.9, "ecolor": "black"})
        b2 = ax.barh(y + h / 2, etaa[ds], h, color=C2, edgecolor="black", linewidth=0.7,
                     xerr=etae[ds], capsize=2, error_kw={"elinewidth": 0.9, "ecolor": "black"})
        b1[0].set_hatch("////")
        b2[0].set_hatch("....")
        b1[0].set_linewidth(1.3)
        b2[0].set_linewidth(1.3)
        ax.set_title(f"({chr(97 + i)}) {ds}", fontweight="bold", pad=8)
        ax.set_yticks(y)
        if i == 0:
            ax.set_yticklabels(variants, fontsize=9.5)
            ax.set_ylabel("Ablation variant", labelpad=36)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Score (%)")
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    q1 = mpatches.Patch(facecolor=C1, edgecolor="black", linewidth=0.7, label="F1 (variants)")
    q2 = mpatches.Patch(facecolor=C1, edgecolor="black", linewidth=1.2, hatch="////", label="Full model (F1)")
    q3 = mpatches.Patch(facecolor=C2, edgecolor="black", linewidth=0.7, label="eTaF1 (variants)")
    q4 = mpatches.Patch(facecolor=C2, edgecolor="black", linewidth=1.2, hatch="....", label="Full model (eTaF1)")
    fig.legend(handles=[q1, q2, q3, q4], loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=10)
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.245, right=0.985, wspace=0.12)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=1000, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
