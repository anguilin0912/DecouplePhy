# -*- coding: utf-8 -*-
"""Figure 7 v2: full 7x5 BATADAL sensitivity heatmap (no blank cells).

Rows are parameters; columns are five tested value levels from low to high.
Each cell shows the tested value and the F1 change relative to the default.
The default configuration cell is framed for each row. Colour encodes F1 drop.
"""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "..", "experiments", "tables", "paper_table10_sensitivity_5seed.csv")
OUT_PNG = os.path.join(HERE, "Figure7_sensitivity_heatmap.png")

PARAMS = [
    ("threshold_factor", "阈值因子 η", 1.1, [0.8, 0.9, 1.0, 1.1, 1.2]),
    ("cusum_factor", "CUSUM上界因子 κ", 3.0, [1, 2, 3, 4, 5]),
    ("d_model", "模型维度 d", 64, [32, 48, 64, 80, 96]),
    ("window_size", "窗口长度 w", 12, [8, 10, 12, 14, 16]),
    ("dl_multiplier", "残差倍率 δ", 0.99, [0.8, 0.9, 0.99, 1.2, 1.4]),
    ("std_factor", "漂移系数 λ", 1.0, [0.5, 0.75, 1.0, 1.25, 1.5]),
    ("debounce", "去抖窗口 b", 1, [1, 2, 4, 6, 8]),
]

rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
default_row = next(r for r in rows if r["parameter"] == "默认配置")
default_f1 = float(default_row["F1_mean"])

lookup = {}
for r in rows:
    if r["parameter"] in {p[0] for p in PARAMS}:
        lookup[(r["parameter"], float(r["value"]))] = r

ncols = 5
nrows = len(PARAMS)
drop = np.zeros((nrows, ncols))
ann = [["" for _ in range(ncols)] for _ in range(nrows)]
improve = np.zeros((nrows, ncols), dtype=bool)
default = np.zeros((nrows, ncols), dtype=bool)
max_drop = 0.0
missing = []

for ri, (key, label, dflt, grid) in enumerate(PARAMS):
    if abs(dflt - round(dflt)) < 1e-9:
        di = next(i for i, v in enumerate(grid) if abs(v - dflt) < 1e-9)
    else:
        di = next(i for i, v in enumerate(grid) if abs(v - dflt) < 1e-9)
    for ci, v in enumerate(grid):
        r = lookup.get((key, float(v)))
        if r is None:
            missing.append((key, v))
            continue
        f1 = float(r["F1_mean"])
        delta = f1 - default_f1
        d = max(0.0, -delta)
        drop[ri, ci] = d
        max_drop = max(max_drop, d)
        improve[ri, ci] = delta > 0.049
        default[ri, ci] = ci == di
        vtxt = "%g" % v
        dtxt = ("%+.1f" % delta) if abs(delta) >= 0.05 else "0.0"
        ann[ri][ci] = vtxt + "\n" + dtxt

if missing:
    raise SystemExit("missing values: %s" % missing)

cmap = LinearSegmentedColormap.from_list("dropgray", ["#ffffff", "#d9d9d9", "#8c8c8c", "#3f3f3f"])
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["SimSun", "Times New Roman"],
    "font.size": 9,
    "axes.linewidth": 0.9,
    "axes.unicode_minus": False,
    "hatch.linewidth": 0.7,
})

fig, ax = plt.subplots(figsize=(6.45, 3.55))
fig.subplots_adjust(left=0.185, right=0.885, top=0.965, bottom=0.185)

im = ax.imshow(drop, cmap=cmap, vmin=0, vmax=max_drop, aspect="auto",
               interpolation="nearest", origin="upper")

ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.1)
ax.tick_params(which="minor", bottom=False, left=False)

for ri in range(nrows):
    for ci in range(ncols):
        if improve[ri, ci]:
            ax.add_patch(Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor="none",
                                   edgecolor="#4d4d4d", hatch="////", linewidth=0.0))
        if default[ri, ci]:
            ax.add_patch(Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor="none",
                                   edgecolor="black", linewidth=1.4))

ax.set_yticks(np.arange(nrows))
ax.set_yticklabels([p[1] for p in PARAMS], fontsize=8.8)
ax.set_xticks(np.arange(ncols))
ax.set_xticklabels(["1", "2", "3", "4", "5"], fontsize=8.2)
ax.set_xlabel("各参数由低到高的5个取值档位", fontsize=8.8, labelpad=3)
ax.tick_params(length=0)

for ri in range(nrows):
    for ci in range(ncols):
        if not ann[ri][ci]:
            continue
        val_line, delta_line = ann[ri][ci].split("\n")
        d = drop[ri, ci]
        color = "white" if d > 0.62 * max_drop else "black"
        weight = "bold" if improve[ri, ci] else "normal"
        ax.text(ci, ri - 0.12, val_line, ha="center", va="center",
                fontsize=8.0, color=color, fontweight=weight)
        ax.text(ci, ri + 0.23, delta_line, ha="center", va="center",
                fontsize=8.0, color=color, fontweight=weight)

cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.018)
cbar.set_label("相对默认配置的F1下降（百分点）", fontsize=8.0, labelpad=4)
cbar.ax.tick_params(labelsize=7.5, length=2)
cbar.set_ticks([0, 5, 10, 15, 20])

if os.environ.get("CHECK_LAYOUT"):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    over = 0
    for t in ax.texts:
        x, y = t.get_position()
        ri, ci = int(round(y)), int(round(x))
        if not (0 <= ri < nrows and 0 <= ci < ncols):
            continue
        bb = t.get_window_extent(renderer)
        x0, y0 = ax.transData.transform((ci - 0.5, ri + 0.5))
        x1, y1 = ax.transData.transform((ci + 0.5, ri - 0.5))
        if bb.x0 < x0 + 1 or bb.x1 > x1 - 1 or bb.y0 < y0 + 1 or bb.y1 > y1 - 1:
            over += 1
            print("OVERFLOW", ri, ci, repr(t.get_text()))
    print("text overflow count:", over)

fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved", OUT_PNG, "max_drop", round(max_drop, 2))
