#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release consistency checks for the DecouplePhy artifact archive and tables.

Run from any directory:  python scripts/verify_release.py
Exit code 0 means all archival/table checks passed.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import build_paper_tables as bpt  # noqa: E402
import build_sensitivity_tables as bst  # noqa: E402

ERRORS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        ERRORS.append(msg)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as fh:
        return list(csv.reader(fh))


def main() -> None:
    # 1. Archive integrity
    count = sum(1 for _ in common.iter_metrics())
    check(count == 519, f"expected 519 archived runs, found {count}")
    keys = ["Precision", "Recall", "F1", "eTaP", "eTaR", "eTaF1", "Scenario-Recall"]
    for tag, ds, seed, f, j in common.iter_metrics():
        for k in keys:
            check(k in j and isinstance(j[k], (int, float)), f"missing/invalid {k} in {f}")
    for tag, ds, seeds in [
        ("abl5_track1", "BATADAL", common.SEEDS), ("abl5_t2only", "HAI", common.SEEDS),
        ("abl5_notrans", "SWaT", common.SEEDS), ("k0_5", "BATADAL", common.SEEDS),
        ("k2_5", "BATADAL", common.SEEDS),
    ]:
        for s in seeds:
            check(common.load_metrics(tag, ds, s) is not None, f"missing run {tag}/{ds}/seed{s}")

    # 2. all_metrics.csv
    all_rows = read_csv(common.TABLES_DIR / "all_metrics.csv")
    check(len(all_rows) - 1 == count, f"all_metrics.csv has {len(all_rows) - 1} rows, expected {count}")

    # 3. Table 8 structural checks + DecouplePhy / calibrated LSTM invariants
    t8 = {r[0]: r for r in read_csv(common.TABLES_DIR / "paper_table8_comparison.csv")[1:]}
    check(len(t8) == 9, f"Table 8 has {len(t8)} methods")
    for method, row in t8.items():
        check(len(row) == 23, f"Table 8 row {method} has {len(row)} columns")
    def parse_cell(value):
        if "±" in value:
            m, s = value.split("±", 1)
            return float(m), float(s)
        return float(value), None

    def runs_from(spec):
        rows_ = []
        for tag, seed in spec:
            j = common.load_metrics(tag, ds, int(seed.replace("seed", "")))
            if j is not None:
                rows_.append(j)
        return rows_

    # row layout: [method, ref, BATADAL(7), HAI(7), SWaT(7)]
    table8_specs = {
        "DecouplePhy": {
            "BATADAL": [("reps5", f"seed{i}") for i in range(1, 6)],
            "HAI": [("testhai", "seed1")] + [("reps5", f"seed{i}") for i in range(2, 6)],
            "SWaT": [("reps5", f"seed{i}") for i in range(1, 6)],
        },
        "GDN": {
            "BATADAL": [("gdn_test2", "seed1")] + [("gdn5", f"seed{i}") for i in range(2, 6)],
            "HAI": [("gdn_hai_test", "seed1")] + [("gdn5", f"seed{i}") for i in range(2, 6)],
            "SWaT": [("gdn_swat_test", "seed1")] + [("gdn5", f"seed{i}") for i in range(2, 6)],
        },
        "iTransformer": {
            "BATADAL": [("it_test", "seed1")] + [("it5", f"seed{i}") for i in range(2, 6)],
            "HAI": [("it_hai_test", "seed1")] + [("it5", f"seed{i}") for i in range(2, 6)],
            "SWaT": [("it_swat_test", "seed1")] + [("it5", f"seed{i}") for i in range(2, 6)],
        },
        "PCGAT": {
            "BATADAL": [("base_pcgat", "seed1")] + [("pcgat5", f"seed{i}") for i in range(2, 6)],
            "HAI": [("pcgat10", f"seed{i}") for i in range(1, 6)],
            "SWaT": [("pcgat10", f"seed{i}") for i in range(1, 6)],
        },
        "LSTM-AE+OCSVM": {
            "BATADAL": [("base_test", "seed1")] + [("lstm5", f"seed{i}") for i in range(2, 6)],
            "HAI": [("lstm_hai_test", "seed1")] + [("lstm5", f"seed{i}") for i in range(2, 6)],
        },
        "GMM-Lime": {
            "BATADAL": [("gmmlime_batadal", f"seed{i}") for i in range(1, 6)],
            "HAI": [("gmmlime_hai", f"seed{i}") for i in range(1, 6)],
            "SWaT": [("gmmlime_swat", f"seed{i}") for i in range(1, 6)],
        },
        "Invariant Rules": {
            "BATADAL": [("inv_0.999_10", f"seed{i}") for i in range(1, 6)],
            "HAI": [("invhai_0.999_15", f"seed{i}") for i in range(1, 6)],
            "SWaT": [("expert_swat_v2", f"seed{i}") for i in range(1, 6)],
        },
    }
    for method, dss in table8_specs.items():
        for ds, spec in dss.items():
            runs_ = runs_from(spec)
            check(bool(runs_), f"Table 8 row {method}/{ds} has no archived runs")
            if not runs_:
                continue
            offset = 2 + 7 * common.DATASETS.index(ds)
            for i, (_short, key) in enumerate(common.TABLE_METRICS):
                cell_mean, cell_std = parse_cell(t8[method][offset + i])
                expected_mean, expected_std = common.mean_std_percent(runs_, key)
                # Table 8 keeps legacy rows at one decimal place; both mean and
                # std are therefore compared with a 0.06 rounding tolerance.
                tol = 0.06
                check(abs(cell_mean - expected_mean) <= tol,
                      f"Table 8 {method}/{ds}/{key} mean {cell_mean} != {expected_mean}")
                if cell_std is not None:
                    check(abs(cell_std - expected_std) <= 0.06,
                          f"Table 8 {method}/{ds}/{key} std {cell_std} != {expected_std}")
                else:
                    check(len(runs_) == 1 or key == "Scenario-Recall",
                          f"Table 8 {method}/{ds}/{key} is missing std for {len(runs_)} runs")

    # LSTM-AE SWaT calibrated row: derive mean±std from the per-seed CSV.
    cal = read_csv(common.TABLES_DIR / "lstm_swat_calibrated_5seed.csv")
    fields = ["Precision", "Recall", "F1", "eTaP", "eTaR", "eTaF1", "Scenario-Recall"]
    cal_rows = [dict(zip(fields, [float(r[4 + i]) for i in range(7)])) for r in cal[1:]]
    offset = 2 + 7 * 2
    for i, (_short, key) in enumerate(common.TABLE_METRICS):
        m, s = common.mean_std_percent(cal_rows, key)
        cell_mean, cell_std = parse_cell(t8["LSTM-AE+OCSVM"][offset + i])
        check(abs(cell_mean - m) <= 0.011, f"Table 8 LSTM-AE SWaT calibrated {key} mean mismatch ({cell_mean} vs {m})")
        check(cell_std is not None and abs(cell_std - s) <= 0.011,
              f"Table 8 LSTM-AE SWaT calibrated {key} std mismatch ({cell_std} vs {s})")

    # Invariant Rules raw SWaT results.json is included in metrics.json.
    inv_swat = common.load_metrics("expert_swat_v2", "SWaT", 1)
    check(inv_swat is not None, "expert_swat_v2/SWaT/seed1/metrics.json missing")

    # 4. Table 9 recomputation
    t9 = read_csv(common.TABLES_DIR / "paper_table9_ablation.csv")
    groups = [("完整模型", "reps5"), ("仅物理轨道", "abl5_track1"),
              ("仅残差Transformer告警", "abl5_t2only"), ("关闭瞬态宽容边界", "abl5_notrans")]
    for label, tag in groups:
        expected = [label]
        for ds in common.DATASETS:
            runs = common.group_metrics(tag, ds)
            for _, key in common.TABLE_METRICS:
                expected.append(common.pct(runs, key))
        got = next((r for r in t9[1:] if r[0] == label), None)
        check(got == expected, f"Table 9 mismatch for {label}")

    # 5. Table 10 recomputation (compact + per-point)
    t10 = read_csv(common.TABLES_DIR / "paper_table10_sensitivity.csv")
    t10p = read_csv(common.TABLES_DIR / "paper_table10_sensitivity_5seed.csv")
    default = common.group_metrics("reps5", "BATADAL")
    check(t10[1][2] == common.pct(default, "F1") and t10[1][3] == common.pct(default, "eTaF1"),
          "Table 10 default row mismatch")
    expected_pts = {("默认配置", "—"), ("threshold_factor", "0.8"), ("threshold_factor", "0.9"),
                    ("threshold_factor", "1.0"), ("threshold_factor", "1.1"), ("threshold_factor", "1.2"),
                    ("threshold_factor", "1.3"), ("cusum_factor", "1"), ("cusum_factor", "2"),
                    ("cusum_factor", "3"), ("cusum_factor", "4"), ("cusum_factor", "5"),
                    ("d_model", "32"), ("d_model", "48"), ("d_model", "64"), ("d_model", "80"), ("d_model", "96"),
                    ("window_size", "8"), ("window_size", "10"), ("window_size", "12"), ("window_size", "14"), ("window_size", "16"),
                    ("dl_multiplier", "0.8"), ("dl_multiplier", "0.9"), ("dl_multiplier", "0.99"), ("dl_multiplier", "1.2"), ("dl_multiplier", "1.4"),
                    ("std_factor", "0.5"), ("std_factor", "0.75"), ("std_factor", "1.0"), ("std_factor", "1.25"), ("std_factor", "1.5"),
                    ("debounce", "1"), ("debounce", "2"), ("debounce", "4"),
                    ("debounce", "6"), ("debounce", "8")}
    got_pts = {(r[0], r[1]) for r in t10p[1:]}
    check(got_pts == expected_pts, "Table 10 per-point rows mismatch")
    for r in t10p[1:]:
        check(len(r) == 8, f"Table 10 per-point row malformed: {r}")
        if r[0] != "默认配置":
            check(r[7] in ("yes", "no"), f"invalid is_default in {r}")

    # 6. HAI/SWaT sensitivity and K-sensitivity recomputation
    s1 = read_csv(common.TABLES_DIR / "paper_table11_sensitivity_hai_swat.csv")
    got1 = [[str(x) for x in row] for row in bst.sensitivity_table()]
    check(s1[1:] == got1, "HAI/SWaT sensitivity table mismatch vs recomputation")
    s2 = read_csv(common.TABLES_DIR / "paper_table_k_sensitivity.csv")
    got2 = [[str(x) for x in row] for row in bst.k_table()]
    check(s2[1:] == got2, "K-sensitivity table mismatch vs recomputation")

    # 7. Figures / coverage present
    for rel in ["experiments/figures/Figure5.pdf", "experiments/figures/Figure6.pdf",
                "experiments/tables/seed_coverage.md",
                "experiments/tables/lstm_swat_calibrated_5seed.csv",
                "analysis/calibrate_lstm_swat.py"]:
        check((common.REPO / rel).exists(), f"missing deliverable {rel}")

    # 8. calibrated LSTM-AE SWaT per-seed file consistency
    cal = read_csv(common.TABLES_DIR / "lstm_swat_calibrated_5seed.csv")[1:]
    check(len(cal) == 5, f"expected 5 calibrated LSTM seeds, found {len(cal)}")
    f1s = [float(r[6]) * 100 for r in cal]
    import statistics
    check(abs(statistics.mean(f1s) - 44.96) < 0.02, "calibrated LSTM SWaT F1 mean mismatch")

    if ERRORS:
        print(f"FAILED: {len(ERRORS)} issue(s)")
        for e in ERRORS:
            print(" -", e)
        raise SystemExit(1)
    print(f"OK: {count} archived runs; Table 8/9/10, HAI/SWaT sensitivity and K-sensitivity tables consistent")


if __name__ == "__main__":
    main()
