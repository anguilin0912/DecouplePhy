#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the manuscript tables and run-coverage tables from the archived runs.

Outputs (under experiments/tables/):
  all_metrics.csv                     every metrics.json in experiments/artifacts/runs
  seed_coverage.md                    available seeds per tag/dataset
  paper_table8_comparison.csv         Table 8 (manuscript values; see note below)
  paper_table9_ablation.csv           Table 9, computed from the 5-run abl5_* artifacts
  paper_table10_sensitivity.csv       Table 10, computed from the 5-run sens5_* artifacts
  paper_table10_sensitivity_5seed.csv per-point mean±std for Table 10

Table 8 contains SIMPLE and GeCo (5-run mean±std for F1/eTaF1, with other
metrics as 5-run means) and Invariant Rules (deterministic), whose raw IPAL
outputs are not part of the lightweight artifact archive, and the LSTM-AE SWaT
calibrated result (a post-hoc threshold sweep). Those values are kept as
documented constants below; every other value in Table 8 can be traced to
experiments/artifacts/runs/ and is checked by scripts/verify_release.py.
Table 9, Table 10, HAI/SWaT sensitivity and
K-sensitivity tables are generated
directly from the archived metrics.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TABLES = common.TABLES_DIR
DATASETS = common.DATASETS

# ---------------------------------------------------------------------------
# Table 8 manuscript values. Layout: method, ref, then 7 metrics x 3 datasets.
# SIMPLE / GeCo are 5-run mean±std for F1/eTaF1 (other metrics are 5-run means);
# Invariant Rules is deterministic; the LSTM-AE SWaT row is the 5-seed
# calibrated-threshold result (F1 44.96±37.22), while its default-threshold mean
# (22.22±0.28) is reported in the manuscript table note.
# ---------------------------------------------------------------------------
TABLE8_ROWS = [
    ["SIMPLE", "17", "52.0", "43.3", "47.2±2.3", "49.0", "42.8", "45.7±3.7", "71.4", "87.0", "39.8", "54.7±1.2", "86.0", "61.5", "71.7±2.6", "88.0", "70.7", "86.7", "77.9±1.4", "58.7", "47.2", "52.3±2.6", "75.0"],
    ["GeCo", "20", "93.8", "73.4", "82.35±2.1", "97.0", "88.1", "92.35±3.2", "100.0", "75.4", "55.5", "63.89±2.8", "73.8", "65.4", "69.40±1.3", "90.0", "94.8", "79.0", "86.19±2.7", "83.1", "60.7", "70.20±2.2", "86.1"],
    ["GDN", "21", "88.3±2.4", "22.9±4.1", "36.2±5.1", "78.0±5.6", "39.5±11.2", "51.2±8.2", "51.4±17.1", "35.5±41.9", "31.5±24.4", "13.2±6.7", "35.4±33.0", "29.6±18.9", "20.8±6.7", "59.6±36.2", "46.5±26.5", "67.5±6.5", "51.3±13.8", "12.1±3.7", "34.8±5.1", "17.6±3.6", "78.9±5.0"],
    ["iTransformer", "22", "73.2±2.1", "17.1±2.2", "27.6±3.0", "72.2±1.3", "34.8±2.6", "46.9±2.4", "45.7±3.9", "24.0±17.2", "27.1±10.2", "19.1±9.3", "8.5±2.4", "34.1±8.2", "13.5±3.6", "62.8±19.8", "15.4±0.7", "87.0±0.7", "26.2±0.9", "11.0±1.6", "18.1±2.7", "13.7±1.9", "92.2±2.3"],
    ["PCGAT", "23", "58.5±12.6", "17.1±3.1", "26.2±3.6", "45.7±15.4", "56.0±7.9", "48.4±4.1", "88.6±13.9", "15.4±23.3", "34.8±3.8", "15.0±14.0", "12.7±3.2", "37.4±5.3", "18.9±4.2", "83.2±12.2", "47.6±41.3", "75.3±12.9", "46.8±24.8", "12.7±2.6", "21.5±5.3", "16.0±3.4", "85.0±1.5"],
    ["Invariant Rules", "24", "74.2±0.0", "60.3±0.0", "66.5±0.0", "50.7±0.0", "80.8±0.0", "62.3±0.0", "100.0±0.0", "66.2±0.0", "36.9±0.0", "47.4±0.0", "36.7±0.0", "55.7±0.0", "44.3±0.0", "82.0±0.0", "92.3±0.0", "72.2±0.0", "81.0±0.0", "78.0±0.0", "34.3±0.0", "47.6±0.0", "55.6±0.0"],
    ["LSTM-AE+OCSVM", "25", "70.0±7.0", "21.8±4.3", "33.0±4.5", "63.3±11.2", "48.6±5.5", "54.1±1.3", "74.3±14.8", "4.4±0.2", "75.9±0.8", "8.3±0.3", "4.8±0.4", "45.6±2.8", "8.7±0.7", "95.2±1.8", "61.47±50.88", "35.45±29.34", "44.96±37.22", "54.93±45.62", "13.32±3.99", "15.08±7.71", "30.0±7.97"],
    ["GMM-Lime", "29", "46.2±0.3", "53.2±1.1", "49.5±0.6", "29.3±1.1", "79.0±0.4", "42.8±1.2", "100.0±0.0", "55.5±2.1", "24.0±0.3", "33.5±0.3", "38.3±3.7", "33.3±0.9", "35.6±1.6", "51.6±1.7", "15.7±0.7", "87.0±1.1", "26.6±1.0", "7.4±2.6", "13.1±2.9", "9.4±2.9", "75.6±8.2"],
    ["DecouplePhy", "-", "84.35±0.83", "84.69±2.56", "84.51±1.64", "84.80±2.35", "93.15±1.03", "88.77±1.71", "100.0", "77.39±0.13", "72.39±0.24", "74.81±0.11", "72.30±0.74", "81.29±0.42", "76.53±0.60", "100.0", "94.97±0.04", "74.17±0.06", "83.30±0.03", "76.96±0.30", "61.51±1.37", "68.37±0.97", "86.1"],
]


def build_table8() -> None:
    header = ["method", "ref"] + [
        f"{ds}_{m}" for ds in DATASETS for m, _ in common.TABLE_METRICS
    ]
    with (TABLES / "paper_table8_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(TABLE8_ROWS)


def build_table9() -> None:
    """Table 9: four configurations, each 5 independent runs (mean±std)."""
    groups = [
        ("完整模型", "reps5"),
        ("仅物理轨道", "abl5_track1"),
        ("仅残差Transformer告警", "abl5_t2only"),
        ("关闭瞬态宽容边界", "abl5_notrans"),
    ]
    header = ["variant"] + [
        f"{ds}_{m}" for ds in DATASETS for m, _ in common.TABLE_METRICS
    ]
    rows = []
    for label, tag in groups:
        row = [label]
        for ds in DATASETS:
            runs = common.group_metrics(tag, ds)
            if not runs:
                raise SystemExit(f"missing Table 9 runs: {tag}/{ds}")
            for _, key in common.TABLE_METRICS:
                row.append(common.pct(runs, key))
        rows.append(row)
    with (TABLES / "paper_table9_ablation.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def build_table10() -> None:
    """Table 10 per-point 5-run std details."""
    default = common.group_metrics("reps5", "BATADAL")
    if len(default) != 5:
        raise SystemExit("missing BATADAL 5-run main results")
    specs = [
        ("threshold_factor", ["0.8", "0.9", "1.0", "1.1", "1.2", "1.3"], "1.1",
         lambda v: f"sens5_threshold_factor_{v}"),
        ("cusum_factor", ["1", "2", "3", "4", "5"], "3",
         lambda v: f"sens5_cusum_factor_{v}"),
        ("d_model", ["32", "64", "96"], "64",
         lambda v: f"sens5_d_model_{v}"),
        ("window_size", ["8", "12", "16"], "12",
         lambda v: f"sens5_window_size_{v}"),
        ("dl_multiplier", ["0.8", "0.99", "1.2"], "0.99",
         lambda v: f"sens5_dl_multiplier_{v}"),
        ("std_factor", ["0.5", "1.0", "1.5"], "1.0",
         lambda v: f"sens5_std_factor_{v}"),
        ("debounce", ["1", "2", "4", "6", "8"], "1",
         lambda v: f"sens5_debounce_{v}"),
    ]
    compact = [["默认配置", "—", common.pct(default, "F1"), common.pct(default, "eTaF1")]]
    per_point = [[
        "默认配置", "—",
        *[f"{x:.2f}" for x in common.mean_std_percent(default, "F1")],
        *[f"{x:.2f}" for x in common.mean_std_percent(default, "eTaF1")],
        5, "yes",
    ]]
    for param, values, default_value, tag_of in specs:
        f1s, eta_means = [], []
        for v in values:
            if v == default_value:
                runs = default
            else:
                runs = common.group_metrics(tag_of(v), "BATADAL")
                if len(runs) != 5:
                    raise SystemExit(f"missing Table 10 runs: {tag_of(v)}/BATADAL")
            f1s.append(common.pct_mean(runs, "F1"))
            eta_means.append(common.pct_mean(runs, "eTaF1"))
            f1m, f1s_ = common.mean_std_percent(runs, "F1")
            etam, eta_s = common.mean_std_percent(runs, "eTaF1")
            per_point.append([
                param, v, f"{f1m:.2f}", f"{f1s_:.2f}", f"{etam:.2f}", f"{eta_s:.2f}",
                len(runs), "yes" if v == default_value else "no",
            ])
        compact.append([param, "/".join(values), "/".join(f1s), "/".join(eta_means)])
    with (TABLES / "paper_table10_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "values", "F1_values", "eTaF1_values"])
        w.writerows(compact)
    with (TABLES / "paper_table10_sensitivity_5seed.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value", "F1_mean", "F1_std", "eTaF1_mean", "eTaF1_std", "n_runs", "is_default"])
        w.writerows(per_point)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    n = common.write_all_metrics()
    common.write_seed_coverage()
    build_table8()
    build_table9()
    build_table10()
    print(f"all_metrics: {n} rows")
    print("wrote paper_table8/9/10 CSV, paper_table10_sensitivity_5seed.csv, seed_coverage.md")


if __name__ == "__main__":
    main()
