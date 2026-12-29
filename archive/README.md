# archive

Historical provenance material. Nothing here is required to rebuild the tables,
figures, or the verification checks in `scripts/` and `analysis/`.

| Path | Contents |
|---|---|
| `server_scripts/` | Original server-side scheduling, threshold-sweep, event-analysis, and packaging scripts used during development. Paths inside (`/root/work/...`) are server paths and need editing before local use. |
| `legacy_analysis/` | Legacy analysis scripts from earlier development (`run-ids.py`, `eval_diagnostics.py`, `eval_baseline_PureTransformer.py`). They contain old relative paths and are kept only for provenance; they are not part of the portable reproduction pipeline. |

The portable entry points are `scripts/run_ids_seed.py` (training/evaluation),
`scripts/build_paper_tables.py` / `scripts/build_sensitivity_tables.py`
(tables), `analysis/plot_main_performance.py` / `analysis/plot_ablation_study.py`
(Figures 5/6), and `scripts/verify_release.py` (consistency checks).
