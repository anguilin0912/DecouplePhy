#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the HAI/SWaT sensitivity and K-sensitivity tables.

* threshold_factor and cusum_factor are 5-run means on all three datasets.
* HAI/SWaT retraining parameters (d_model, window_size, dl_multiplier,
  std_factor) are single runs (seed=1) because a full 5-run SWaT retraining
  sweep takes about 8-10 hours; the `n_runs` column records this explicitly.
* K=0 is 5-run on BATADAL and single-run on HAI/SWaT; K=2 is 5-run on BATADAL
  and not run on HAI/SWaT (candidate enumeration is quadratic in sensors).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TABLES = common.TABLES_DIR


def sensitivity_table():
    rows = []
    for ds in ["HAI", "SWaT"]:
        default = common.group_metrics("reps5", ds)
        if len(default) != 5:
            raise SystemExit(f"missing 5-run default for {ds}")
        rows.append([ds, "default", "—",
                     f"{common.mean_std_percent(default, 'F1')[0]:.2f}", f"{common.mean_std_percent(default, 'F1')[1]:.2f}",
                     f"{common.mean_std_percent(default, 'eTaF1')[0]:.2f}", f"{common.mean_std_percent(default, 'eTaF1')[1]:.2f}",
                     5, "yes"])
        specs = [
            ("threshold_factor", ["0.8", "0.9", "1.0", "1.1", "1.2", "1.3"], "1.1", 5),
            ("cusum_factor", ["1", "2", "3", "4", "5"], "3", 5),
            ("d_model", ["32", "64", "96"], "64", 1),
            ("window_size", ["8", "12", "16"], "12", 1),
            ("dl_multiplier", ["0.8", "1.2", "1.6"] if ds == "HAI" else ["1.1", "1.5", "1.9"],
             "1.2" if ds == "HAI" else "1.5", 1),
            ("std_factor", ["2.0", "2.8", "3.6"] if ds == "HAI" else ["1.0", "1.5", "2.0"],
             "2.8" if ds == "HAI" else "1.5", 1),
            ("debounce", ["1", "2", "4", "6", "8"], "2" if ds == "HAI" else "6", 5),
        ]
        for param, values, default_value, n_expected in specs:
            for v in values:
                if v == default_value:
                    runs = default
                else:
                    tag = f"sens5_{param}_{v}"
                    runs = common.group_metrics(tag, ds)
                    if not runs:
                        raise SystemExit(f"missing sensitivity runs: {tag}/{ds}")
                f1m, f1s = common.mean_std_percent(runs, "F1")
                etam, etas = common.mean_std_percent(runs, "eTaF1")
                rows.append([ds, param, v, f"{f1m:.2f}", f"{f1s:.2f}",
                             f"{etam:.2f}", f"{etas:.2f}", len(runs),
                             "yes" if v == default_value else "no"])
    return rows


def k_table():
    rows = []
    k0_bat = common.group_metrics("k0_5", "BATADAL")
    k2_bat = common.group_metrics("k2_5", "BATADAL")
    full = {ds: common.group_metrics("reps5", ds) for ds in common.DATASETS}
    k0_single = {
        "HAI": common.group_metrics("k0_single_5", "HAI", seeds=[1]),
        "SWaT": common.group_metrics("k0_single_5", "SWaT", seeds=[1]),
    }

    def four(runs):
        if not runs:
            return ["", "", "", ""]
        f1m, f1s = common.mean_std_percent(runs, "F1")
        etam, etas = common.mean_std_percent(runs, "eTaF1")
        return [f"{f1m:.2f}", f"{f1s:.2f}", f"{etam:.2f}", f"{etas:.2f}"]

    rows.append(["BATADAL"] + four(k0_bat) + four(full["BATADAL"]) + four(k2_bat))
    rows.append(["HAI"] + four(k0_single["HAI"]) + four(full["HAI"]) + ["", "", "", ""])
    rows.append(["SWaT"] + four(k0_single["SWaT"]) + four(full["SWaT"]) + ["", "", "", ""])
    return rows


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / "paper_table11_sensitivity_hai_swat.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "parameter", "value", "F1_mean", "F1_std", "eTaF1_mean", "eTaF1_std", "n_runs", "is_default"])
        w.writerows(sensitivity_table())
    with (TABLES / "paper_table_k_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "K0_F1_mean", "K0_F1_std", "K0_eTaF1_mean", "K0_eTaF1_std",
                    "K1_F1_mean", "K1_F1_std", "K1_eTaF1_mean", "K1_eTaF1_std",
                    "K2_F1_mean", "K2_F1_std", "K2_eTaF1_mean", "K2_eTaF1_std"])
        w.writerows(k_table())
    print("wrote paper_table11_sensitivity_hai_swat.csv and paper_table_k_sensitivity.csv")


if __name__ == "__main__":
    main()
