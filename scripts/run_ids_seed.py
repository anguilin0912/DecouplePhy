#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run IPAL experiments (train + live + evaluate) for one IDS/dataset over seeds.

Run from anywhere after installing the IPAL packages. By default the repository
root is the parent of this script's directory; override with DECOUPLEPHY_ROOT.
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = os.environ.get("DECOUPLEPHY_ROOT", str(Path(__file__).resolve().parents[1]))

DATASETS = {
    "SWaT": {
        "train": "SWaT_Dataset_Normal_v1.state.gz",
        "test": ["SWaT_Dataset_Attack_v0.state.gz"],
        "skip": 80000,
    },
    "HAI": {
        "train": "train1.state.gz",
        "test": ["test1.state.gz", "test2.state.gz", "test3.state.gz", "test4.state.gz", "test5.state.gz"],
        "skip": 0,
    },
    "BATADAL": {
        "train": "BATADAL_dataset03.state.gz",
        "test": ["BATADAL_dataset04.state.gz", "BATADAL_test_dataset.state.gz"],
        "skip": 0,
    },
}


def run(cmd, log, env=None, check=True):
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("\n$ " + cmd + "\n")
        lf.flush()
        p = subprocess.run(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")


def require_tool(name):
    if shutil.which(name) is None:
        raise SystemExit(
            f"required command '{name}' not found. Install the IPAL packages first "
            "(see README Section 3/6); on Windows use WSL/Linux because the pipeline "
            "uses zcat/tail and ipal-iids."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["BATADAL", "HAI", "SWaT"])
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--cpus", type=int, default=1,
                    help="runtime worker count only (recorded in config.json); does not change trained weights")
    ap.add_argument("--ids", default="DecouplePhy")
    ap.add_argument("--config-template", default=None)
    ap.add_argument("--out-root", default=os.path.join(REPO, "experiments", "artifacts", "runs"),
                    help="default matches the archived layout read by build_paper_tables.py")
    ap.add_argument("--tag", default="seed")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--reuse-model", default=None)
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    require_tool("ipal-iids")
    require_tool("ipal-evaluate")
    base_cfg_path = args.config_template or os.path.join(REPO, "config", f"{args.dataset}.json")
    if not os.path.exists(base_cfg_path):
        raise SystemExit(f"config template not found: {base_cfg_path}")
    base_cfg = json.load(open(base_cfg_path, encoding="utf-8"))
    if args.ids not in base_cfg:
        raise SystemExit(f"IDS {args.ids} not in {base_cfg_path}")
    train_path = os.path.join(REPO, "datasets", args.dataset, spec["train"])
    if not os.path.exists(train_path):
        raise SystemExit(f"dataset file not found: {train_path} (see datasets/README.md)")
    for test in spec["test"]:
        p = os.path.join(REPO, "datasets", args.dataset, test)
        if not os.path.exists(p):
            raise SystemExit(f"dataset file not found: {p} (see datasets/README.md)")
    if args.reuse_model and not os.path.exists(args.reuse_model):
        raise SystemExit(f"reuse model not found: {args.reuse_model}")

    for seed in [int(x) for x in args.seeds.split(",")]:
        run_dir = os.path.join(args.out_root, args.tag, args.dataset, f"seed{seed}")
        os.makedirs(run_dir, exist_ok=True)
        cfg = json.loads(json.dumps(base_cfg))
        ids_cfg = cfg[args.ids]
        if args.ids == "DecouplePhy":
            if args.epochs is not None:
                ids_cfg["epochs"] = args.epochs
        ids_cfg["seed"] = seed
        ids_cfg["cpus"] = args.cpus
        ids_cfg["model-file"] = "./model"
        if args.ids == "PCGAT":
            ids_cfg["dataset_name"] = args.dataset
        for item in args.override:
            key, value = item.split("=", 1)
            try:
                ids_cfg[key] = json.loads(value)
            except Exception:
                ids_cfg[key] = value
        cfg_path = os.path.join(run_dir, "config.json")
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        log = os.path.join(run_dir, "run.log")
        open(log, "w").close()
        if args.reuse_model:
            shutil.copyfile(args.reuse_model, os.path.join(run_dir, "model"))
            args.skip_train = True

        t0 = time.time()
        if args.skip_train:
            if not os.path.exists(os.path.join(run_dir, "model")):
                raise SystemExit(
                    f"--skip-train requires an existing model at {run_dir}/model "
                    "or --reuse-model <path>"
                )
            train_s = 0.0
            print(f"[{args.dataset} seed{seed}] training skipped, reusing {run_dir}/model", flush=True)
        else:
            # training
            run(
                f"zcat {train_path} | tail -n +{spec['skip']} | "
                f"ipal-iids --log info --retrain --config {cfg_path} --train.state -",
                log,
            )
            train_s = time.time() - t0
            print(f"[{args.dataset} seed{seed}] trained in {train_s:.1f}s", flush=True)

        # live outputs (single-threaded: per-state inference with 16 threads is >100x slower)
        live_env = os.environ.copy()
        live_env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        outs = []
        for test in spec["test"]:
            live = os.path.join(REPO, "datasets", args.dataset, test)
            out = os.path.join(run_dir, test + ".out.gz")
            outs.append(out)
            run(
                f"ipal-iids --log info --config {cfg_path} --live.state {live} --output {out}",
                log,
                env=live_env,
            )
        joined = os.path.join(run_dir, f"{args.dataset}.state.gz")
        with gzip.open(joined, "wt") as fout:
            for out in outs:
                with gzip.open(out, "rt") as fin:
                    fout.write(fin.read())
                os.remove(out)

        eval_json = os.path.join(run_dir, "results.json")
        attacks = os.path.join(REPO, "datasets", args.dataset, "attacks.json")
        run(
            f"ipal-evaluate --attacks {attacks} --output {eval_json} {joined}",
            log,
        )
        res = json.load(open(eval_json, encoding="utf-8"))
        metrics = {k: res.get(k) for k in ["Precision", "Recall", "F1", "eTaP", "eTaR", "eTaF1"]}
        metrics["Scenario-Recall"] = res.get("Detected-Scenarios-Percent")
        metrics["train_seconds"] = train_s
        metrics["total_seconds"] = time.time() - t0
        json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8"), indent=2)
        print(f"[{args.dataset} seed{seed}] {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})}", flush=True)


if __name__ == "__main__":
    main()
