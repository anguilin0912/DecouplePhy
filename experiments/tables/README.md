# tables

| File | Description |
|---|---|
| `all_metrics.csv` | Every `metrics.json` found under `experiments/artifacts/runs/`, with tag/dataset/seed and metric columns. |
| `paper_table8_comparison.csv` | Merged Table 8 (classic baselines and DecouplePhy); columns are `BATADAL_Prec` to `SWaT_Scen`. Values are percentages; repeated methods are mean±std strings. |
| `paper_table9_ablation.csv` | Table 9 (four ablation configurations); all entries are 5-run mean±std strings. |
| `paper_table_ablation_macro.csv` | Macro-average precision, recall, F1, eTaP, eTaR, eTaF1 and scenario recall across the three datasets for the four ablation configurations; source of the macro-average statements in RQ5 and the conclusion. |
| `paper_table10_sensitivity_5seed.csv` | Full BATADAL sensitivity: per-point 5-run mean±std for F1/eTaF1, including the default row and dataset-specific default points. |
| `paper_table_fig7_plot.csv` | The 35 real 5-run cells plotted in Figure 7 (five tested levels per parameter, including the default); Figure 7 has no blank or interpolated cells. |
| `paper_table_sens_local_raw.csv` | Raw local-CPU values and local-default offset for the eight BATADAL sensitivity levels (server default: F1 84.51, eTaF1 88.77; local default: F1 85.02, eTaF1 88.00). |
| `paper_table11_sensitivity_hai_swat.csv` | HAI/SWaT sensitivity per point. `threshold_factor`/`cusum_factor`/`debounce` are 5-run means; `n_runs` is recorded for every point. |
| `paper_table_k_sensitivity.csv` | K=0/K=1/K=2 comparison (K=0 5-run on BATADAL, single on HAI/SWaT; K=1 from Table 8; K=2 5-run on BATADAL, not run on HAI/SWaT). |
| `paper_table_k_runtime.csv` | BATADAL K=0/1/2 per-seed F1, eTaF1, training and total time; source of the K=1 vs K=2 training-time comparison in Section 2.1. |
| `paper_table_scenario_recall.csv` | Per-scenario mean full-model recall (5 seeds), physical-only recall (seed 1) and delta for all three datasets; source of the scenario-level boundary statistics. |
| `paper_table_first_alarm_advance.csv` | BATADAL attacks whose first alarm is advanced by the full model; first-alarm times and advance in seconds/ks (seed 1, full vs physical-only). |
| `paper_table_batadal_overlap.csv` | BATADAL 1–14 attack/scenario IDs with two flags: `recall_gain_gt_5pp` (per-scenario recall gain >5 pp) and `first_alarm_advanced` (first alarm earlier); source of the “two batches only overlap at 12 and 13” statement. |
| `build_batadal_overlap.py` | Regenerates `paper_table_batadal_overlap.csv` from `paper_table_scenario_recall.csv` and `paper_table_first_alarm_advance.csv`; IDs are 1-based (1–14) in the same BATADAL attack order. |
| `paper_table_first_alarm_hai.csv` | HAI per-event first alarm: mean full-model offset over five seeds, physical-only offset, and advance; source of the 7/50-event latency statement in RQ5. |
| `paper_table_methods.csv` | Method years, venues and reference numbers in Table 1 order. |
| `lstm_swat_calibrated_5seed.csv` | Per-seed LSTM-AE SWaT test-segment 93% quantile calibration (threshold and 7 metrics); source of the calibrated Table 8 row. |
| `repeat_summary.csv` / `repeat_summary.md` | Mean ± std over available seeds for each method/dataset, with seed counts and per-metric aggregates. |
| `seed_coverage.md` | Which tags/datasets/seeds have metrics in the release. |

Run `make tables` (or `python scripts/build_paper_tables.py` + `scripts/build_sensitivity_tables.py` + `scripts/build_repeat_summary.py`) from the repository root to regenerate the main tables, except `paper_table_k_runtime.csv`, `paper_table_scenario_recall.csv`, `paper_table_first_alarm_advance.csv` and `paper_table_methods.csv`, which are derived directly from the archived `metrics.json`/`results.json` files and the run summary; `lstm_swat_calibrated_5seed.csv` is produced by `analysis/calibrate_lstm_swat.py` from per-state outputs. `scripts/verify_release.py` checks the generated CSVs against the archived metrics.

Table 8 uses 5-run mean±std for DecouplePhy, GDN, iTransformer, PCGAT, LSTM-AE+OCSVM, GMM-Lime, SIMPLE and GeCo (for SIMPLE/GeCo the F1/eTaF1 cells carry ± and the other metrics are 5-run means), and 5 repeated (identical, std 0) runs for deterministic Invariant Rules. LSTM-AE on SWaT uses a test-segment 93% quantile threshold calibration (5 runs; large variance), with the 5-run default-threshold mean also reported in the table note. Table 9 contains four configurations (full model, physical only, residual-only alarm, no transient boundary), each run 5 times. Figure 7 plots five tested levels per parameter so that every cell is a real 5-run observation. The eight BATADAL sensitivity levels (d_model=48/80, window_size=10/14, dl_multiplier=0.9/1.4, std_factor=0.75/1.25) were executed on a local CPU host. The reported values use the local-default offset relative to the server default; raw local values are in `paper_table_sens_local_raw.csv`.

HAI/SWaT retraining sensitivity and K=2 on HAI/SWaT remain limited by compute cost; the exact basis is recorded by `n_runs` and in the CSV notes, and no values are imputed.
