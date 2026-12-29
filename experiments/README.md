# experiments

This directory stores the experiment artifacts used in the paper. Raw per-state outputs (`.state.gz`) and trained models are intentionally excluded because of size; the small, auditable artifacts are included.

```text
experiments/
├── artifacts/
│   └── runs/<tag>/<dataset>/seed<k>/
│       ├── metrics.json    # Precision, Recall, F1, eTaP, eTaR, eTaF1, Scenario-Recall, timings
│       ├── results.json    # full IPAL evaluation report
│       ├── config.json     # exact config for this run (seed included)
│       └── run.log         # training/inference log
├── tables/
│   ├── all_metrics.csv                    # every metrics.json in artifacts
│   ├── paper_table8_comparison.csv        # merged Table 8 values
│   ├── paper_table9_ablation.csv          # Table 9 (5-run mean±std)
│   ├── paper_table10_sensitivity_5seed.csv # Figure 7 BATADAL sensitivity (5-run mean±std)
│   ├── paper_table_fig7_plot.csv          # 35 real cells plotted in Figure 7
│   ├── paper_table_sens_local_raw.csv     # raw local-CPU values for the eight BATADAL sensitivity levels + local-default offset
│   ├── paper_table11_sensitivity_hai_swat.csv # HAI/SWaT sensitivity
│   ├── paper_table_k_sensitivity.csv      # K=0/1/2 comparison
│   ├── paper_table_k_runtime.csv          # K=1 vs K=2 BATADAL training time
│   ├── paper_table_scenario_recall.csv    # scenario-level full vs physical-only recall
│   ├── paper_table_first_alarm_advance.csv # BATADAL first-alarm advances
│   ├── paper_table_first_alarm_hai.csv    # HAI per-event first-alarm advances
│   ├── paper_table_ablation_macro.csv     # macro-average ablation metrics
│   ├── paper_table_methods.csv            # method years/venues/references (Table 1 order)
│   ├── lstm_swat_calibrated_5seed.csv     # LSTM-AE SWaT q=0.93 calibrated seeds
│   ├── repeat_summary.csv / repeat_summary.md  # mean±std over available seeds
│   └── seed_coverage.md                   # which seeds exist for which method/dataset
└── figures/
    ├── Figure7.png                        # BATADAL hyperparameter sensitivity heatmap
    ├── Figure5.pdf
    └── Figure6.pdf
```

## Tag naming

The tags in `artifacts/runs/` are the raw server run tags; they differ from the method names in the manuscript:

| Method | Run tag(s) | Notes |
|---|---|---|
| DecouplePhy seeds 1–5 | `reps5` (BATADAL seed1–5, HAI seed2–5, SWaT seed1–5), `testhai` (HAI seed1) | Seeded repeats on the server; seed1 HAI was run separately. |
| GDN | `gdn_test2`, `gdn_hai_test`, `gdn_swat_test`, `gdn5` | `gdn5` holds seeds 2–5. |
| iTransformer | `it_test`, `it_hai_test`, `it_swat_test`, `it5` | `it5` holds seeds 2–5 (and resumed SWaT seeds 4–5). |
| PCGAT | `base_pcgat` (BATADAL seed1), `pcgat5` (BATADAL seeds 2–5), `pcgat10` (HAI/SWaT seeds 1–5) | `pcgat10` is the reduced 10-epoch/60k-window config for HAI/SWaT; all five seeds are included. |
| LSTM-AE+OCSVM | `base_test` (BATADAL seed1), `lstm5`, `lstm_hai_test`, `lstm_swat_test` | `lstm5` holds seeds 2–5; SWaT default-threshold seed1 is `lstm_swat_test`; the test-segment 93% quantile calibrated 5-seed results are reported in Table 8 (large seed variance). |
| Invariant Rules | `inv_0.999_10` (BATADAL, seeds 1–5), `invhai_0.999_15` (HAI, seeds 1–5), `expert_swat_v2` (SWaT, seeds 1–5) | Deterministic: 5 repeated runs give identical values (std 0); SWaT uses expert rules; BATADAL/HAI use the data-driven adaptation. |
| GMM-Lime | `gmmlime_batadal`, `gmmlime_hai`, `gmmlime_swat` | Seeds 1–5 use the same dataset-specific n_components/threshold_quantile settings. |
| Ablations (5 seeds) | `abl5_track1`, `abl5_t2only`, `abl5_notrans` | Seeds 1–5 on all three datasets; `abl5_track1` is deterministic (std 0). The earlier single-run `abl_track1_*`, `abl_t2only_*`, `abl_notrans_*` runs are retained for provenance. `abl_maxlen*` remain exploratory and are not in the final paper. |
| Sensitivity (BATADAL, 5 seeds) | `sens5_threshold_factor_*`, `sens5_cusum_factor_*`, `sens5_debounce_*`, `sens5_d_model_*`, `sens5_window_size_*`, `sens5_dl_multiplier_*`, `sens5_std_factor_*` | BATADAL 5-seed sweeps; online-only parameters (`threshold_factor`, `cusum_factor`, `debounce`) reuse the full-model seeds, while the other parameters retrain. |
| BATADAL sensitivity levels (5 seeds) | `sens5_d_model_48/80`, `sens5_window_size_10/14`, `sens5_dl_multiplier_0.9/1.4`, `sens5_std_factor_0.75/1.25` | Executed on a local CPU host. The CSVs use the local-default offset relative to the server default; raw values are in `paper_table_sens_local_raw.csv`. |
| Sensitivity (HAI/SWaT) | same `sens5_*` tags under `HAI/` and `SWaT/` | `threshold_factor`/`cusum_factor`/`debounce` are 5-seed runs; every sensitivity point records its `n_runs` in the CSV. HAI/SWaT `dl_multiplier`/`std_factor` sweeps use dataset-specific default-centered values (HAI: 0.8/1.2/1.6 and 2.0/2.8/3.6; SWaT: 1.1/1.5/1.9 and 1.0/1.5/2.0). |
| K sensitivity | `k0_5` (BATADAL seeds 1–5; HAI/SWaT seed1 under `k0_single_5`), `k2_5` (BATADAL seeds 1–5) | `max_formel_length=0/2`. K=2 on HAI/SWaT was not run because candidate enumeration scales quadratically with sensor count; earlier single-run `abl_maxlen*` tags are retained for provenance. |

## Notes

- `all_metrics.csv`, `seed_coverage.md`, Table 8/9 CSVs, Figure 7 BATADAL sensitivity and `repeat_summary.*` are generated by the table builders; `paper_table_k_runtime.csv`, `paper_table_scenario_recall.csv`, `paper_table_first_alarm_advance.csv` and `paper_table_methods.csv` are derived directly from archived runs and the run summary. They reflect the files actually present under `artifacts/runs/`.
- `make tables figures verify` reruns all builders, Figures 5/6 and the release consistency checks.
- The archive intentionally keeps some exploratory tags that are not used by the final tables (`sens_*` single-run BATADAL sweeps, `abl_maxlen*` pilot runs, `inv_*`/`invhai_*` threshold tuning, `abl_*` single-run pilot runs, `seedtest`). They are retained for provenance and are ignored by the table builders; the tag mapping above identifies the canonical tags used by Table 8/9 and Figure 7.
- Multiple seeds may share a tag (for example `it5` contains BATADAL, HAI and SWaT seeds). Always filter by both `tag` and `dataset`.
- Values in `metrics.json` are fractions in `[0,1]`; tables report percentages.
- `results.json` can be passed to `ipal-evaluate` or parsed directly for per-scenario recall.
- K=0/K=1/K=2 runs are used in Section 2.1; `max_formel_length=1` remains the default, and K=1/K=2 runtime is in `paper_table_k_runtime.csv`.
