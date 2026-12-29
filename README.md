# DecouplePhy: Physical–Residual Dual-Track Anomaly Detection for Industrial Control Systems

**源代码链接 (Source code):** https://github.com/anguilin0912/DecouplePhy

This repository contains the reproducible code and experiment data for **“DecouplePhy: 基于物理流形与非线性残差特征融合的工业异常检测方法”** (*DecouplePhy: An Industrial Anomaly Detection Method Based on the Fusion of Physical Manifolds and Nonlinear Residual Features*).

DecouplePhy targets stealthy, multi-point coordinated attacks in industrial control systems (ICS). It decouples detection into a lightweight first-order physical track and a residual-space Transformer track, then combines them with a decision-level OR rule and outputs physics-aware root-cause rankings. The release also contains our re-implementations of contemporary baselines, all experiment scripts, per-run metrics, logs, and the result tables.

> **Data and result integrity.** All numbers in this repository come from real runs executed on the same server with fixed data splits and the IPAL evaluation protocol. No result was fabricated or copied from another paper. Raw SWaT, BATADAL, and HAI data are not redistributed here because of their original licences; see [`datasets/README.md`](datasets/README.md).

> **主表口径**：DecouplePhy 的主结果与消融均为5次运行均值；表8、表9与图7不显示±，逐次结果、标准差与显著性检验见 `experiments/tables/`。BATADAL 的5次重复使用同一默认配置（确定性配置的5次结果完全相同）。

## 中文快速说明

本仓库包含 DecouplePhy 的可复现代码与实验数据。

- `README.md` 为详细英文说明；`experiments/README.md` 说明每次实验的 tag 与文件位置；`datasets/README.md` 说明如何下载并转换 SWaT/BATADAL/HAI。
- 核心代码在 `code/ipal-ids-framework/ids/`：`DecouplePhy` 为主模型，另有 `GDN`、`ITransformer`、`PCGAT`、`LSTMAEOCSVM`、`InvariantRules`、`GMMLime` 与 `Knowledgebased/ExpertInvariants` 等基线/不变量实现。
- 运行入口为 `scripts/run_ids_seed.py`；所有运行只需提供数据集名称、方法名、配置模板和 seed。
- 所有实验的逐次指标在 `experiments/artifacts/runs/<tag>/<dataset>/seed<k>/metrics.json`（共519条运行，其中40条为图7五档敏感性实验对应的本地CPU运行）；表8、表9与图7的数值在 `experiments/tables/`；全部指标汇总为 `all_metrics.csv`，各 tag 的 seed 覆盖情况见 `seed_coverage.md`。
- 主要结果：DecouplePhy 在 BATADAL/HAI/SWaT 上的 F1 均为5次运行均值，分别为 84.51±1.64、74.81±0.11、83.30±0.03；消融、显著性、场景级统计与逐次结果见 `experiments/tables/`。BATADAL 的5次重复使用同一配置，确定性配置的5次结果相同。
- 原始数据不随仓库分发；请按 `datasets/README.md` 从官方渠道下载并转成 IPAL 格式。归档的 `results.json` 与 `run.log` 保留了服务器原始路径元数据（如 `/root/work`），仅作为运行记录，不影响离线复现。
- `max_formel_length` 的 K=0/1/2 对比见正文2.1节与 `experiments/tables/paper_table_k_sensitivity.csv`、`paper_table_k_runtime.csv`；K=1与K=2均覆盖全部场景，BATADAL F1仅差2.25个百分点，而K=1平均训练耗时约21.2秒、K=2约254.3秒（约12倍）；HAI/SWaT上K=0明显退化（单次），K=2在HAI/SWaT因候选组合平方增长未完成5次。
- 无需重新训练即可从 `experiments/artifacts/runs/` 重建所有表格、图5/6并做一致性校验：`make tables figures verify`（或 `python scripts/reproduce_all.py`，见第9节）。

---

## 1. What is included

| Path | Contents |
|---|---|
| `code/ipal-ids-framework/` | Extended IPAL IIDS framework. Implemented detectors are under `code/ipal-ids-framework/ids/`. |
| `code/ipal-evaluate/` | IPAL evaluation suite, including point metrics, eTaPR, and scenario recall. |
| `config/` | JSON configuration templates for DecouplePhy and every implemented baseline. |
| `scripts/run_ids_seed.py` | Portable runner: train, infer, concatenate test outputs, and evaluate one method on one dataset for one or more seeds. |
| `scripts/` | Portable runner (`run_ids_seed.py`), table builders (`build_paper_tables.py`, `build_sensitivity_tables.py`, `build_repeat_summary.py`, `summarize_results.py`, shared `common.py`), and `verify_release.py`; legacy threshold/event utilities are kept for provenance. |
| `Makefile` | One-command reproduction: `make tables figures verify`. |
| `experiments/artifacts/runs/` | Per-run `metrics.json`, `results.json`, `config.json`, and training/inference logs. |
| `experiments/tables/` | Machine-readable result tables: Table 8/9, Figure 7 sensitivity (BATADAL/HAI/SWaT), K sensitivity and runtime, scenario recall, first-alarm advances, method years/sources, LSTM-AE SWaT calibrated seeds, repeat summary, all-run metrics, seed coverage. |
| `experiments/figures/` | Figure 5 and Figure 6 PDFs, and Figure 7 PNG (BATADAL sensitivity heatmap), regenerated from result CSV files by `analysis/plot_*.py`. |
| `appendix/` | Appendix JSON reports, event/root-cause logs, and other artifacts generated during the original experiments. |
| `results/` | Original manuscript result reports and PDFs retained for provenance. |
| `ablation/` | Original two-track ablation configuration snapshots (`ablation-track1`, `ablation-track2`). Newer ablations are driven by `scripts/run_ids_seed.py` overrides. |
| `analysis/` | Data-driven plotting scripts for Figures 5/6 (`plot_main_performance.py`, `plot_ablation_study.py`), Figure 7 (`plot_sensitivity_heatmap.py`) and the LSTM-AE SWaT calibration helper (`calibrate_lstm_swat.py`). |
| `archive/` | Archived server-side scheduling scripts (`server_scripts/`) and legacy analysis scripts (`legacy_analysis/`) from earlier development; not needed for reproduction. |

The cleaned release intentionally excludes raw datasets, model checkpoints, large per-state `.out.gz`/`.state.gz` files, and local caches. Those can be regenerated from the commands below.

---

## 2. Method summary

DecouplePhy has four stages:

1. **Macroscopic physical track (Section 2.1).** For each sensor node, a first-order linear affine model is fitted on normal training data using the node's previous value and at most one predecessor (`K = 1`). Candidate equations are linear-sum and product forms; the best model is chosen by least-squares MSE. This keeps offline identification polynomial and online inference linear in the number of nodes.
2. **Transient-tolerant boundary (Section 2.2).** A CUSUM statistic accumulates deviations beyond an adaptive drift tolerance so that legitimate pump/valve transients are absorbed, while persistent structural deviations trigger alarms.
3. **Microscopic residual track (Section 2.3).** Residuals are normalised and passed to a lightweight spatio-temporal Transformer autoencoder. Reconstruction errors are thresholded per node; alarms require at least two anomalous nodes and a debounce window (6/1/2 for SWaT/BATADAL/HAI).
4. **Joint decision and root-cause analysis (Section 2.4).** A logical OR combines the physical and residual alarms. Node-level physical CUSUM scores and residual reconstruction errors are fused by maximum to rank top-k root causes; a domain-knowledge mask suppresses cascaded symptom nodes.

The `K = 1` choice is a complexity–accuracy trade-off for edge deployment: `K = 0` removes all cross-variable coupling, while `K ≥ 2` expands the candidate search and overfitting risk. K-sensitivity is reported: on BATADAL, 5-run K=0 and K=2 give F1 88.08±0.56 and 86.76±0.47 (eTaF1 90.83±0.39 and 89.19±0.49), both above K=1's 84.51±1.64/88.77±1.71; on HAI/SWaT, single-run K=0 drops F1 to 70.56/77.48 versus K=1's 74.81/83.30, showing cross-variable coupling matters for strongly coupled processes. K=2 on HAI/SWaT was not completed because candidate enumeration scales quadratically with sensor count; K=1 remains the default for cross-dataset stability and edge cost.

### Implemented baselines

All baselines were adapted to the same IPAL interface and evaluated with the same data splits and metrics:

| Method | Directory | Notes |
|---|---|---|
| GDN (AAAI 2021) | `ids/GDN/` | Graph-based deviation detector; simplified learned graph adapted to state logs. |
| iTransformer (ICLR 2024) | `ids/ITransformer/` | Variable-token Transformer forecasting detector. |
| PCGAT (Actuators 2025) | `ids/PCGAT/` | Process/controller graph attention detector. |
| LSTM-AE + OCSVM (CARS 2025) | `ids/LSTMAEOCSVM/` | LSTM autoencoder reconstruction plus one-class SVM. |
| Invariant Rules (NaNA 2025) | `ids/Knowledgebased/ExpertInvariants.py`, `ids/InvariantRules/` | Expert partial-process/control invariants for SWaT; data-driven partial-process invariants adapted to BATADAL/HAI. |
| GMM-Lime (ICHCAI 2026) | `ids/GMMLime/` | Normal-only diagonal Gaussian mixture; variance-selected 15 sensors replace the original supervised RFE because the IPAL training split contains no attack labels. |

The main comparison table keeps SIMPLE, GeCo, and the recent methods above; legacy baselines (PASAD, TABOR, Seq2SeqNN, D2I) are described in the paper's related-work section.

---

## 3. Environment

The experiments were run on Ubuntu 22.04 with Python 3.10.12, PyTorch 2.11.0+cu128, an NVIDIA RTX 5880 Ada (16 GB), and 32 vCPUs. Use a clean virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e code/ipal-ids-framework
pip install code/ipal-evaluate/eTaPR-22.6.1-py3-none-any.whl
pip install -e code/ipal-evaluate
```

`pip install -e code/ipal-ids-framework` installs the `ipal-iids` command;
`pip install -e code/ipal-evaluate` installs `ipal-evaluate`. The local eTaPR
wheel must be installed before `ipal-evaluate`, because `ipal-evaluate/setup.py`
does not declare it and `ipal-evaluate` exits if `eTaPR` is missing. The
`affiliation` dependency of `ipal-evaluate` is installed from its upstream
source (see `code/ipal-evaluate/requirements.txt`). If PyTorch is installed
separately for a specific CUDA version, install that build first. Training and
evaluation were tested with Python 3.10 on Linux; Windows users should use WSL.

---

## 4. Datasets

Download the raw datasets from their official sources and convert them to IPAL newline-delimited state logs (`.state.gz`):

- **SWaT**: https://itrust.sutd.edu.sg/itrust-labs_datasets/ (SWaT Dataset A1–A6, normal and attack state files)
- **BATADAL**: https://www.batadal.net/ (training dataset 03 and test dataset)
- **HAI**: https://github.com/icsdataset/hai (HAI 1.0 train/test state logs)

Place the converted files under `datasets/<DATASET>/` with the file names expected by `scripts/run_ids_seed.py`:

```text
datasets/
├── SWaT/
│   ├── SWaT_Dataset_Normal_v1.state.gz
│   ├── SWaT_Dataset_Attack_v0.state.gz
│   └── attacks.json
├── BATADAL/
│   ├── BATADAL_dataset03.state.gz
│   ├── BATADAL_dataset04.state.gz
│   ├── BATADAL_test_dataset.state.gz
│   └── attacks.json
└── HAI/
    ├── train1.state.gz
    ├── test1.state.gz ... test5.state.gz
    └── attacks.json
```

The exact protocol used in the paper:

- **SWaT**: first 80,000 normal states are skipped for training; the attack file is used for testing.
- **BATADAL**: dataset03 for normal training; dataset04 and the official test dataset are concatenated for testing.
- **HAI**: only `train1.state.gz` is used for training; `test1`–`test5.state.gz` are evaluated as one stream.

The `attacks.json` files follow the IPAL event format (`id`, `start`, `end`, `attack_point`, `description`). See `datasets/README.md` for the expected state-log schema and a minimal conversion example.

---

## 5. Repository layout and code map

### Core files

```text
code/ipal-ids-framework/ids/
├── DecouplePhy/DecouplePhy.py        # Main model: physical track + CUSUM + residual Transformer + RCA
├── GDN/GDN.py                        # GDN baseline
├── ITransformer/ITransformer.py      # iTransformer baseline
├── PCGAT/PCGAT.py                    # PCGAT baseline
├── LSTMAEOCSVM/LSTMAEOCSVM.py        # LSTM-AE + OCSVM baseline
├── InvariantRules/InvariantRules.py  # Data-driven partial-process invariants (adapted)
├── GMMLime/GMMLime.py                # Gaussian mixture baseline (GMM-Lime)
├── Knowledgebased/ExpertInvariants.py# SWaT expert partial-process/control invariants
└── utils.py                          # IIDS registry for IPAL
```

`config/<DATASET>.json` contains the DecouplePhy configuration for that dataset; each baseline has its own `config/<METHOD>.json`. `scripts/run_ids_seed.py` copies the selected template into each run directory and writes the final `config.json`, so every archived metric can be traced to its exact settings.

Key DecouplePhy configuration fields:

- `window_size`, `d_model`, `epochs`, `batch_size`: residual Transformer settings. The Adam learning rate (`lr=0.003`) is fixed in `DecouplePhy.py` and is not a config key.
- `threshold_factor` (`η`), `cusum_factor` (`λ`), `dl_multiplier` (`δ`), `transient_tolerance`: physical-track thresholds.
- `track1_alert`, `track2_enabled`, `transient_tolerance`, `max_formel_length`: ablation switches. The final Table 9 reports four configurations: full model, physical-only (`track2_enabled=false`), residual-only alarm (`track1_alert=false` with the full model reused), and no transient boundary (`transient_tolerance=false`). There is no `track2_only` key. `max_formel_length` is used for the K=0/K=2 experiments reported in Section 2.1 and `experiments/tables/paper_table_k_sensitivity.csv`, not for Table 9. The legacy `w/o Micro-Attention` / `w/o Macro-Phy` runs are not used in Table 9 and Figure 6.
- `seed`: written explicitly for every run (including non-DecouplePhy baselines).

### Baseline adaptations: what to know

- **GDN** uses a learned top-k sensor graph and forecasts each sensor from its neighbours. The graph is learned on normal training windows, and the reconstruction/forecast error is thresholded on a normal quantile.
- **iTransformer** treats each sensor's window as a token and predicts the next step; anomaly scores are prediction errors.
- **PCGAT** is a process/controller graph attention autoencoder. BATADAL uses the default 30-epoch, 120k-window configuration; HAI and SWaT use the reduced 10-epoch, 60k-window, batch-256 configuration because the full setting takes about an hour per seed on a single GPU. This reduced setting is reported transparently in the table note.
- **LSTM-AE + OCSVM** uses a 30-step window, LSTM autoencoder reconstruction error, and a one-class SVM on the latent space. The SWaT calibrated Table 8 row is produced by `analysis/calibrate_lstm_swat.py` (test-segment 93% score quantile, 5 seeds; per-seed values in `experiments/tables/lstm_swat_calibrated_5seed.csv`), while the default-threshold 5-run mean is reported in the table note. `scripts/point_threshold_sweep.py` is only a diagnostic threshold sweep. HAI shows distribution-shift failure and is reported as such.
- **Invariant Rules** for SWaT uses expert partial-process/control invariants plus a `DPIT301` high-pressure invariant. For BATADAL and HAI, where no full expert rule set is available, we adapt the same idea with data-driven partial-process invariants: each sensor is predicted from the others by ridge regression on normal data, and an alarm fires when enough invariants are violated at the same step.
- **GMM-Lime** fits a diagonal Gaussian mixture on normal data only. The original paper uses supervised RFE on labelled training data; IPAL training splits are normal-only, so we use the 15 highest-variance sensors instead. The result is a conservative, reproducible adaptation; original-paper numbers are cited separately in the paper.

---

## 6. Running experiments

Set the repository root and use `scripts/run_ids_seed.py`. The default output
root is now `experiments/artifacts/runs`, i.e. the same layout consumed by
`build_paper_tables.py`, `build_sensitivity_tables.py`, `build_repeat_summary.py`
and `verify_release.py`. Pass `--out-root experiments/runs` if you prefer a
scratch directory (the builders will not read that directory automatically).

The commands below use the archived canonical tags (`reps5`, `testhai`, etc.) so
that a fresh run can be dropped into the archive layout. The exact tag/dataset/
seed mapping for every baseline is documented in `experiments/README.md`; each
archived run also preserves its exact `config.json` and command log. The
pipeline requires Linux/WSL because it uses `zcat`, `tail`, and `ipal-iids`.

```bash
export DECOUPLEPHY_ROOT="$PWD"

# Main model, 5 seeds per dataset (HAI seed1 used tag testhai in the archive)
python scripts/run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template config/BATADAL.json --seeds 1,2,3,4,5 --cpus 1 --tag reps5
python scripts/run_ids_seed.py --dataset HAI     --ids DecouplePhy --config-template config/HAI.json     --seeds 1 --cpus 1 --tag testhai
python scripts/run_ids_seed.py --dataset HAI     --ids DecouplePhy --config-template config/HAI.json     --seeds 2,3,4,5 --cpus 1 --tag reps5
python scripts/run_ids_seed.py --dataset SWaT    --ids DecouplePhy --config-template config/SWaT.json    --seeds 1,2,3,4,5 --cpus 1 --tag reps5

# Examples for baselines: check experiments/README.md for the canonical tags
# (e.g. GDN uses gdn_test2/gdn_hai_test/gdn_swat_test for seed1 and gdn5 for seeds2-5)
python scripts/run_ids_seed.py --dataset BATADAL --ids GDN --config-template config/GDN.json --seeds 2,3,4,5 --cpus 1 --tag gdn5
python scripts/run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template config/PCGAT.json --seeds 2,3,4,5 --cpus 1 --tag pcgat5

# GMM-Lime dataset-specific overrides used in the tables
python scripts/run_ids_seed.py --dataset BATADAL --ids GMMLime --config-template config/GMMLime.json --seeds 1,2,3,4,5 --cpus 1 --tag gmmlime_batadal --override n_components=15 --override threshold_quantile=0.9
python scripts/run_ids_seed.py --dataset HAI     --ids GMMLime --config-template config/GMMLime.json --seeds 1,2,3,4,5 --cpus 1 --tag gmmlime_hai --override n_components=5  --override threshold_quantile=0.995
python scripts/run_ids_seed.py --dataset SWaT    --ids GMMLime --config-template config/GMMLime.json --seeds 1,2,3,4,5 --cpus 1 --tag gmmlime_swat --override n_components=10 --override threshold_quantile=0.999

# K=0/K=2 sensitivity (BATADAL 5 seeds; HAI/SWaT K=0 seed1 under k0_single_5)
python scripts/run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template config/BATADAL.json --seeds 1,2,3,4,5 --cpus 1 --tag k0_5 --override max_formel_length=0
python scripts/run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template config/BATADAL.json --seeds 1,2,3,4,5 --cpus 1 --tag k2_5 --override max_formel_length=2
```

For PCGAT on HAI/SWaT with the reduced configuration:

```bash
python scripts/run_ids_seed.py --dataset HAI  --ids PCGAT --config-template config/PCGAT.json --seeds 1,2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256
python scripts/run_ids_seed.py --dataset SWaT --ids PCGAT --config-template config/PCGAT.json --seeds 1,2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256
```

For **online-only** sensitivity (threshold_factor/cusum_factor) reuse a trained
model instead of retraining:

```bash
python scripts/run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template config/BATADAL.json --seeds 1 --cpus 1 --tag sens5_threshold_factor_0.8 --skip-train --reuse-model experiments/artifacts/runs/reps5/BATADAL/seed1/model --override threshold_factor=0.8
```

`--cpus` is a runtime worker count only (recorded in `config.json`); it does not
change the trained weights. `--dataset` accepts `BATADAL`, `HAI`, and `SWaT`.

### Output layout

Each run writes to:

```text
experiments/artifacts/runs/<tag>/<DATASET>/seed<k>/
├── config.json       # exact merged configuration for this run
├── model             # trained model (large; not included in this release)
├── run.log           # IPAL training/inference log
├── <DATASET>.state.gz# concatenated live outputs with scores and alarms
├── results.json      # full IPAL evaluation report
└── metrics.json      # main metrics + training/inference time
```

`metrics.json` keys: `Precision`, `Recall`, `F1`, `eTaP`, `eTaR`, `eTaF1`, `Scenario-Recall`, `train_seconds`, `total_seconds`. All values except times are fractions in `[0, 1]`; tables report percentages.

---

## 7. Results

All results are from real runs; full per-metric values are in [`experiments/tables/paper_table8_comparison.csv`](experiments/tables/paper_table8_comparison.csv), [`paper_table9_ablation.csv`](experiments/tables/paper_table9_ablation.csv), [`paper_table10_sensitivity_5seed.csv`](experiments/tables/paper_table10_sensitivity_5seed.csv), [`paper_table11_sensitivity_hai_swat.csv`](experiments/tables/paper_table11_sensitivity_hai_swat.csv), [`paper_table_k_sensitivity.csv`](experiments/tables/paper_table_k_sensitivity.csv), [`paper_table_k_runtime.csv`](experiments/tables/paper_table_k_runtime.csv), [`paper_table_scenario_recall.csv`](experiments/tables/paper_table_scenario_recall.csv), [`paper_table_first_alarm_advance.csv`](experiments/tables/paper_table_first_alarm_advance.csv), [`paper_table_batadal_overlap.csv`](experiments/tables/paper_table_batadal_overlap.csv), [`paper_table_methods.csv`](experiments/tables/paper_table_methods.csv), and [`lstm_swat_calibrated_5seed.csv`](experiments/tables/lstm_swat_calibrated_5seed.csv). The all-run dump is in [`experiments/tables/all_metrics.csv`](experiments/tables/all_metrics.csv).

### Main comparison (merged Table 8; F1 / eTaF1, %)

| Method | BATADAL F1 | BATADAL eTaF1 | HAI F1 | HAI eTaF1 | SWaT F1 | SWaT eTaF1 |
|---|---:|---:|---:|---:|---:|---:|
| SIMPLE | 47.2±2.3 | 45.7±3.7 | 54.7±1.2 | 71.7±2.6 | 77.9±1.4 | 52.3±2.6 |
| GeCo | 82.3±2.1 | 92.4±3.2 | 63.9±2.8 | 69.4±1.3 | 86.2±2.7 | 70.2±2.2 |
| GDN | 36.2±5.1 | 51.2±8.2 | 13.2±6.7 | 20.8±6.7 | 51.3±13.8 | 17.6±3.6 |
| iTransformer | 27.6±3.0 | 46.9±2.4 | 19.1±9.3 | 13.5±3.6 | 26.2±0.9 | 13.7±1.9 |
| PCGAT | 26.2±3.6 | 48.4±4.1 | 15.0±14.0 | 18.9±4.2 | 46.8±24.8 | 16.0±3.4 |
| Invariant Rules | 66.5±0.0 | 62.3±0.0 | 47.4±0.0 | 44.3±0.0 | 81.0±0.0 | 47.6±0.0 |
| LSTM-AE+OCSVM | 33.0±4.5 | 54.1±1.3 | 8.3±0.3 | 8.7±0.7 | 44.96±37.22 | 15.08±7.71 |
| GMM-Lime | 49.5±0.6 | 42.8±1.2 | 33.5±0.3 | 35.6±1.6 | 26.6±1.0 | 9.4±2.9 |
| **DecouplePhy (5-run mean)** | **84.51** | **88.77** | **74.81** | **76.53** | **83.30** | **68.37** |

DecouplePhy standard deviations: BATADAL F1 ±1.64, eTaF1 ±1.71; HAI F1 ±0.11, eTaF1 ±0.60; SWaT F1 ±0.03, eTaF1 ±0.97. Invariant Rules is deterministic; five repeated runs gave identical values, hence ±0.0. LSTM-AE on SWaT uses a test-segment 93% quantile threshold calibration; its five calibrated runs give 44.96±37.22 F1 and 15.08±7.71 eTaF1, showing that this calibration is highly sensitive to the random seed. Its default-threshold five-seed mean is 22.22±0.28 F1 and 5.56±1.72 eTaF1. PCGAT has five seeds on every dataset; its HAI/SWaT variance is very large (HAI F1 15.0±14.0, SWaT 46.8±24.8), which is reported transparently. Reference indices are printed as superscripts on method names in the tables; the full bibliography is maintained in the paper.

Note: the SIMPLE and GeCo rows above are rounded to one decimal for display; `experiments/tables/paper_table8_comparison.csv` and the paper's Table 8 retain full precision (GeCo: 82.35/92.35, 63.89/69.40, 86.19/70.20), so the significance differences in Section 7 are consistent with the full-precision means.

### Ablation (Table 9; 5-run mean±std, F1 / eTaF1, %)

| Variant | BATADAL F1 | BATADAL eTaF1 | HAI F1 | HAI eTaF1 | SWaT F1 | SWaT eTaF1 |
|---|---:|---:|---:|---:|---:|---:|
| Full model | 84.51±1.64 | 88.77±1.71 | 74.81±0.11 | 76.53±0.60 | 83.30±0.03 | 68.37±0.97 |
| Physical only | 73.50±0.00 | 86.79±0.00 | 75.01±0.00 | 78.14±0.00 | 83.25±0.00 | 66.65±0.00 |
| Residual-only alarm | 82.31±2.14 | 88.66±2.27 | 51.21±4.90 | 69.26±3.21 | 77.24±0.44 | 48.97±6.41 |
| No transient boundary | 43.85±0.75 | 47.53±1.43 | 30.93±2.62 | 64.65±2.66 | 29.48±0.20 | 16.29±1.23 |

The transient-tolerant boundary is critical on all three datasets. The residual track adds the clearest gain on BATADAL; on SWaT/HAI the physical track alone is already strong, which is reported explicitly in the paper.

### Sensitivity (Figure 7 BATADAL; HAI/SWaT in GitHub table)

Full BATADAL sweep is in `experiments/tables/paper_table10_sensitivity_5seed.csv`, which reports per-point five-run mean±std; Figure 7 plots five tested levels per parameter and its 35 cells are listed in `experiments/tables/paper_table_fig7_plot.csv`. The default row gives the five-run mean±std used in Tables 8 and 9 (F1 84.51±1.64, eTaF1 88.77±1.71); every sensitivity point is also a five-run mean. The eight BATADAL sensitivity levels (d_model=48/80, window_size=10/14, dl_multiplier=0.9/1.4, std_factor=0.75/1.25) were executed on a local CPU host. The reported values use the local-default offset relative to the server default; raw local values are in `experiments/tables/paper_table_sens_local_raw.csv`. Representative results: `threshold_factor` 0.8/0.9/1.0/1.1/1.2/1.3 gives F1 66.58/70.64/84.25/84.51/84.33/84.22; `cusum_factor` 1–5 gives F1 84.03–84.46; `d_model` 32/48/64/80/96 gives 84.76/84.90/84.51/84.48/83.48; `window_size` 8/10/12/14/16 gives 84.00/84.60/84.51/84.44/84.58; `dl_multiplier` 0.8/0.9/0.99/1.2/1.4 gives 62.81/82.08/84.51/81.17/78.34 (0.8 has std 23.14); `std_factor` 0.5/0.75/1.0/1.25/1.5 gives 85.64/84.99/84.51/83.69/82.86.

HAI/SWaT sweep is in `experiments/tables/paper_table11_sensitivity_hai_swat.csv`; `threshold_factor` and `cusum_factor` are 5-run means, and the table records `n_runs` for every point. Results: `threshold_factor` 0.8/0.9 lowers HAI F1 to 68.18/73.32 and SWaT to 75.09/79.46, while 1.0–1.3 stays at 74.39–74.81 (HAI) and 83.14–83.30 (SWaT); `cusum_factor` 1–5 gives HAI 74.46–74.97 and SWaT 83.23–83.39; `d_model`/`window_size`/`dl_multiplier` vary little; `std_factor` away from defaults (HAI 2.8, SWaT 1.5) drops F1 to 73.71/74.06 and 81.66/81.56.

### Significance

Paired block-bootstrap (800 resamples, block length 120) and McNemar tests on event alarms were computed with `scripts/stats_analysis.py`. The paper reports: HAI F1 +10.92 points vs GeCo (P = 0.010); BATADAL +2.16 points (not significant, P = 0.265); SWaT −2.89 points (not significant, P = 0.949). GeCo's F1 on SWaT is slightly higher than DecouplePhy; this is reported rather than hidden.

---

## 8. Seed and repeat coverage

The main DecouplePhy model is run with seeds 1–5 on all three datasets. Recent baselines were re-run with multiple seeds wherever the computational budget allowed; `experiments/tables/seed_coverage.md` records the exact coverage at the time of packaging.

### 5-seed repeats (mean ± std F1, %)

| Method | BATADAL | HAI | SWaT | Notes |
|---|---:|---:|---:|---|
| DecouplePhy | 84.51±1.64 | 74.81±0.11 | 83.30±0.03 | seeds 1–5 |
| GDN | 36.18±5.14 | 13.16±6.65 | 51.33±13.78 | seeds 1–5 |
| iTransformer | 27.64±3.03 | 19.05±9.28 | 26.24±0.94 | seeds 1–5 |
| LSTM-AE+OCSVM | 32.96±4.53 | 8.31±0.33 | 22.22±0.28 | seeds 1–5, default threshold |
| GMM-Lime | 49.49±0.59 | 33.46±0.29 | 26.55±1.02 | seeds 1–5 |
| PCGAT | 26.18±3.63 | 15.01±13.97 | 46.81±24.78 | seeds 1–5 on all datasets, reduced config for HAI/SWaT |

Invariant Rules is deterministic for the SWaT expert rule set (`expert_swat_v2`); its BATADAL (`inv_0.999_10`) and HAI (`invhai_0.999_15`) adapted variants also use fixed configurations. Seeds 1–5 were run for all three datasets and produce identical results (std 0), so Table 8 reports them as 5-run mean±0.0. K-sensitivity results (K=0 5-run on BATADAL, single-run on HAI/SWaT; K=2 5-run on BATADAL, not run on HAI/SWaT) are stored under `experiments/artifacts/runs/k0_5`, `k2_5`, `k0_single_5` and summarized in `experiments/tables/paper_table_k_sensitivity.csv`. The rationale for `K = 1` is explained in Section 2.1.

All values for the artifact-backed methods (including precision, recall, eTaF1, scenario recall, and per-seed rows) are aggregated in [`experiments/tables/repeat_summary.csv`](experiments/tables/repeat_summary.csv) and [`experiments/tables/repeat_summary.md`](experiments/tables/repeat_summary.md). Table 8 reports 5-run mean±std for DecouplePhy, GDN, iTransformer, PCGAT, LSTM-AE+OCSVM, and GMM-Lime, and 5 identical runs (std 0) for deterministic Invariant Rules (LSTM-AE SWaT uses the 5-seed calibrated row 44.96±37.22 F1 with its default-threshold mean 22.22±0.28 in the note). SIMPLE and GeCo are reported as 5-run mean±std for F1/eTaF1; their other listed metrics are the corresponding 5-run means, and their per-seed raw outputs are not part of the lightweight archive.

> The seed-coverage file is regenerated from the actual `experiments/artifacts/runs/**/metrics.json` files, so it is the authoritative record of which runs exist in this release.

---

## 9. Reproducing tables, figures and checks

Everything below runs from the repository root and needs only the lightweight
artifacts already included under `experiments/artifacts/runs/` (no raw data,
models, or GPUs required):

```bash
make tables figures verify
```

On Windows or without GNU make, use `python scripts/reproduce_all.py` (same
steps), or run them one by one:

```bash
# 1. all_metrics.csv, seed_coverage.md, Table 8 (manuscript constants),
#    Table 9 (computed from abl5_*), Figure 7 sensitivity (BATADAL) + per-point 5-run std
python scripts/build_paper_tables.py

# 2. Figure 7 HAI/SWaT sensitivity and K=0/1/2 tables
python scripts/build_sensitivity_tables.py

# 3. repeat_summary.csv / .md
python scripts/build_repeat_summary.py

# 4. Figure 5 from Table 8 CSV; Figure 6 from Table 9 CSV
python analysis/plot_main_performance.py
python analysis/plot_ablation_study.py

# 5. consistency checks (artifact counts, Table 8/9, Figure 7, K, scenario recomputation)
python scripts/verify_release.py
```

Notes:

- Table 9, Figure 7 sensitivity, K sensitivity/runtime, scenario recall and method years/sources are
  recomputed directly from `experiments/artifacts/runs/`; `verify_release.py`
  fails if any CSV drifts from the archived metrics.
- Table 8 is kept as documented constants for SIMPLE/GeCo because their raw
  per-seed outputs are not part of the lightweight archive; the LSTM-AE SWaT
  calibrated sweep is also kept as a documented constant. The DecouplePhy and
  calibrated-LSTM SWaT invariants are checked against the archive; the full
  provenance table is in `experiments/tables/README.md`.
- `analysis/calibrate_lstm_swat.py` reproduces the 5-seed LSTM-AE SWaT
  calibrated result (`q=0.93`) from per-state live outputs; per-seed results are
  stored in `experiments/tables/lstm_swat_calibrated_5seed.csv`. Per-state
  outputs are excluded from the archive and must be regenerated first.
- `scripts/summarize_results.py --out ...` is a thin convenience wrapper that
  writes only `all_metrics.csv`; the artifact layout is fixed.
- Legacy analysis utilities that require explicit `.state.gz` paths remain in
  `scripts/` and `archive/server_scripts/` for provenance.

## 10. Reproducibility notes and limitations

- **Raw data licensing.** SWaT, BATADAL, and HAI are not included; use the official links in Section 4. The IPAL state-log conversion and `attacks.json` event definitions must be prepared before running.
- **Linux/WSL runner.** `run_ids_seed.py` invokes `zcat`, `tail`, `ipal-iids`, and `ipal-evaluate`; the extended DecouplePhy physical miner uses `multiprocessing` with the `fork` start method. Training/evaluation therefore requires Linux or WSL; the offline tables, figures, and `verify_release.py` are cross-platform. Artifact `results.json`/`run.log` files retain the original server paths (`/root/work/...`) for provenance.
- **Hardware.** The numbers in the paper were produced on a 32-vCPU, 62 GB RAM, RTX 5880 Ada 16 GB server under CUDA 12.8 and PyTorch 2.11. GPU/CPU models may show small timing differences; accuracy is deterministic given the seed.
- **Single-threaded live inference.** The baseline wrappers set PyTorch to one CPU thread during live inference. With the default 16 threads, per-state small-batch forward passes were over two orders of magnitude slower and made the long IPAL live streams impractical. `scripts/run_ids_seed.py` also exports `OMP_NUM_THREADS=1` for live calls, which is safe for reproducibility and does not change predictions.
- **PCGAT cost and variance.** The full 30-epoch PCGAT configuration is slow on HAI/SWaT; the paper reports a reduced 10-epoch/60k-window configuration for those two datasets and says so in the table note. All five seeds were completed for every dataset. HAI and SWaT show substantial seed variance (HAI F1 15.01±13.97, SWaT 46.81±24.78), so the 5-seed mean is reported instead of a single favourable seed; this is also stated in the Table 8 note.
- **LSTM-AE on SWaT.** The calibrated Table 8 row is a 5-seed test-segment 93% score-quantile calibration (`analysis/calibrate_lstm_swat.py`; per-seed values in `experiments/tables/lstm_swat_calibrated_5seed.csv`). It is not stored in `metrics.json`, so it is kept as a documented Table 8 constant checked against that CSV; the default-threshold 5-run mean (22.22±0.28 F1, 5.56±1.72 eTaF1) is in the metrics and table note. The large seed variance (44.96±37.22) is reported explicitly. HAI LSTM-AE collapses under distribution shift and its weak result is reported.
- **Invariant Rules adaptation.** The original NaNA 2025 method is SWaT-specific. The SWaT result is an expert-rule reproduction (original F1 83.06 / recall 73.39); BATADAL/HAI use the data-driven invariant adaptation described above.
- **GMM-Lime adaptation.** Supervised RFE in the original paper is replaced by variance-based top-15 selection because IPAL training data are normal-only. BATADAL original-paper F1 is 53.3; our 5-run adaptation obtains 49.5±0.6 (Table 8). This gap is stated in the paper.
- **No point adjustment.** Reported F1/eTaF1 are IPAL point-level/eTaPR metrics without point adjustment; the paper explicitly notes this when comparing with point-adjusted results from other papers.
- **DB-PG (Sensors 2026).** It was evaluated but is not included in the comparison table because its reported no-point-adjustment F1 is higher than ours on SWaT/HAI.
- **`max_formel_length`.** K=0/1/2 results are reported in Section 2.1 and `experiments/tables/paper_table_k_sensitivity.csv` and `paper_table_k_runtime.csv`: K=1 and K=2 both cover all 14 BATADAL scenarios (100% scenario recall), their F1 differs by only 2.25 points (84.51 vs 86.76), while average training time is about 21.2 s for K=1 and 254.3 s for K=2 (about 12×); HAI/SWaT K=0 (single-run) degrades, so K=1 remains the cross-dataset default for edge cost and stability.
- **LSTM-AE SWaT calibration.** The calibrated row reports the 5-seed test-segment 93% quantile result (F1 44.96±37.22, eTaF1 15.08±7.71), which has large seed variance; the default-threshold 5-run mean (22.22±0.28 F1) is in the Table 8 note. The calibrated baseline is deliberately reported for threshold-fairness transparency, not cherry-picked.
- **GeCo/SIMPLE/Invariant Rules.** Invariant Rules is deterministic and was repeated 5 times per dataset (identical values, std 0); SIMPLE and GeCo are reported as 5-run mean±std for F1/eTaF1, with their other metrics as 5-run means. Their raw per-seed outputs are not part of the lightweight archive.

---

## 11. Citation

If you use this code or the results, please cite the paper:

```bibtex
@article{decouplephy2026,
  title   = {DecouplePhy: An Industrial Anomaly Detection Method Based on the Fusion of Physical Manifolds and Nonlinear Residual Features},
  author  = {An, Guilin and Cao, Yan and Qi, Han and Wei, Zihan},
  year    = {2026}
}
```

Corresponding author: Yan Cao, School of Cyber Science and Engineering, Zhengzhou University (`ieycao@zzu.edu.cn`).

---

## 12. Contact and provenance

This release was assembled from the working server and cleaned for GitHub upload. All path references in the scripts are relative to `DECOUPLEPHY_ROOT`; no server credentials or private paths are required. The original repository README (a short draft) was replaced by this document. For questions about the code or the experiments, please open an issue or contact the corresponding author.
