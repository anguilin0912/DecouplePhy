# server_scripts（归档：服务器原始调度与后处理脚本）

本目录归档本研究实验在云服务器 `/root/work` 下使用的原始脚本，作为实验过程记录；其中的路径（如 `/root/work/...`）为服务器路径，**本地直接运行前需要调整路径**。当前可移植入口是 `scripts/run_ids_seed.py`、`scripts/build_*.py`、`scripts/verify_release.py` 与 `analysis/plot_*.py`；本目录中的队列脚本只反映当时的调度过程，不保证覆盖后续的 5 次敏感性/K 实验。

- 可移植复现入口见上一级 `scripts/run_ids_seed.py` 与 `README.md`；
- 队列脚本（`queue_*.sh`）记录了各基线/消融/续跑实验的实际启动参数，例如：
  - `queue_resume_gpu.sh` / `queue_resume_cpu.sh`：iTransformer、GDN、PCGAT、GMM-Lime、LSTM-AE 的 seed 续跑；
  - `queue_parallel_gdn.sh` / `queue_parallel_lstm.sh` / `queue_parallel_pcgat.sh`：并行续跑；
  - `queue_pcgat_remaining.sh`：PCGAT HAI/SWaT seeds 2–5；
  - `sens_run.sh`、`sens_retrain_batadal.sh`：BATADAL 敏感性实验；
- 后处理脚本：`stats_analysis.py`、`threshold_sweep.py`、`point_threshold_sweep.py`、`calibrate_lstm_swat.py`、`summarize_results.py`、`window_filter_sweep.py` 等；
- `patch_threads.py` 记录了修复 PyTorch 默认多线程导致逐状态推理过慢的补丁；
- `pack_remote.py` / `pack_code_remote.py` 为服务器打包脚本。

模型权重、原始数据集、`runs/` 下的 `.state.gz` 输出和 wheel 安装包未纳入源码发布包。
