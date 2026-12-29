# config

Configuration templates for IPAL. `run_ids_seed.py` loads a template, injects `seed`, `cpus`, and `model-file`, then writes the final `config.json` into `experiments/artifacts/runs/<tag>/<dataset>/seed<k>/` (default output root; override with `--out-root`).

| File | Purpose |
|---|---|
| `BATADAL.json`, `HAI.json`, `SWaT.json` | DecouplePhy configuration for each dataset (baselines use their own files below). |
| `GDN.json` | GDN baseline. |
| `ITransformer.json` | iTransformer baseline. |
| `PCGAT.json` | PCGAT baseline (`dataset_name` is set automatically by the runner). |
| `LSTMAEOCSVM.json` | LSTM-AE + OCSVM baseline. |
| `InvariantRules.json` | Data-driven partial-process invariant baseline (BATADAL/HAI). |
| `ExpertInvariants.json` | SWaT expert partial-process/control invariant baseline. |
| `GMMLime.json` | GMM-Lime baseline; dataset-specific overrides: BATADAL `n_components=15, threshold_quantile=0.9`; HAI `5, 0.995`; SWaT `10, 0.999`. |

Default values are the ones used for the final runs unless an `--override` appears in the README command examples. The exact settings of every archived run are preserved in its `config.json`.

Dataset-specific DecouplePhy defaults (`std_factor`/λ, `dl_multiplier`/δ, `debounce`/b):
BATADAL `1.0/0.99/1`, HAI `2.8/1.2/2`, SWaT `1.5/1.5/6`.
The sensitivity sweeps in Tables 10/S1 are produced with `--override`:
`threshold_factor` 0.8–1.3, `cusum_factor` 1–5, `debounce` 1/2/4/6/8, `d_model` 32/96,
`window_size` 8/16, and dataset-centred `dl_multiplier`/`std_factor`
(BATADAL 0.8/1.2 and 0.5/1.5; HAI 0.8/1.6 and 2.0/3.6; SWaT 1.1/1.9 and 1.0/2.0).
K-sensitivity uses `--override max_formel_length=0` or `2`.
