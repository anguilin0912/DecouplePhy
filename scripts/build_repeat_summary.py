# -*- coding: utf-8 -*-
import csv, glob, json, os, statistics
from collections import defaultdict

REL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
root = os.path.join(REL, "experiments", "artifacts", "runs")
metrics = {}
for f in glob.glob(os.path.join(root, "*", "*", "seed*", "metrics.json")):
    parts = os.path.relpath(f, root).replace("\\", "/").split("/")
    tag, ds, seed = parts[0], parts[1], parts[2]
    metrics[(tag, ds, seed)] = json.load(open(f, encoding="utf-8"))

specs = {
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
    "LSTM-AE+OCSVM": {
        "BATADAL": [("base_test", "seed1")] + [("lstm5", f"seed{i}") for i in range(2, 6)],
        "HAI": [("lstm_hai_test", "seed1")] + [("lstm5", f"seed{i}") for i in range(2, 6)],
        "SWaT": [("lstm_swat_test", "seed1")] + [("lstm5", f"seed{i}") for i in range(2, 6)],
    },
    "GMM-Lime": {
        "BATADAL": [("gmmlime_batadal", f"seed{i}") for i in range(1, 6)],
        "HAI": [("gmmlime_hai", f"seed{i}") for i in range(1, 6)],
        "SWaT": [("gmmlime_swat", f"seed{i}") for i in range(1, 6)],
    },
    "PCGAT": {
        "BATADAL": [("base_pcgat", "seed1")] + [("pcgat5", f"seed{i}") for i in range(2, 6)],
        "HAI": [("pcgat10", f"seed{i}") for i in range(1, 6)],
        "SWaT": [("pcgat10", f"seed{i}") for i in range(1, 6)],
    },
    "Invariant Rules": {
        "BATADAL": [("inv_0.999_10", f"seed{i}") for i in range(1, 6)],
        "HAI": [("invhai_0.999_15", f"seed{i}") for i in range(1, 6)],
        "SWaT": [("expert_swat_v2", f"seed{i}") for i in range(1, 6)],
    },
}

out_rows = []
md = ["# Repeat summary\n", "Mean ± standard deviation over available seeds for each artifact-backed method and dataset. DecouplePhy is the 5-run main result; deterministic/single-run methods (Invariant Rules) show a single value, and LSTM-AE SWaT uses the default threshold (the calibrated 5-seed row is in `lstm_swat_calibrated_5seed.csv`).\n",
      "| Method | Dataset | Seeds | F1 (%) | eTaF1 (%) | Prec. (%) | Rec. (%) | eTaP (%) | eTaR (%) | Scen. (%) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for method, dss in specs.items():
    for ds, runs in dss.items():
        js = []
        found = []
        for tag, seed in runs:
            j = metrics.get((tag, ds, seed))
            if j:
                js.append(j); found.append(seed.replace("seed", ""))
        if not js:
            continue
        def ms(key):
            vals = [j[key] * 100 for j in js if j.get(key) is not None]
            if not vals:
                return ""
            return f"{statistics.mean(vals):.2f}±{statistics.stdev(vals):.2f}" if len(vals) > 1 else f"{vals[0]:.2f}"
        row = {"method": method, "dataset": ds, "n": len(js), "seeds": ",".join(found),
               "F1_mean_sd": ms("F1"), "eTaF1_mean_sd": ms("eTaF1"), "Prec_mean_sd": ms("Precision"),
               "Rec_mean_sd": ms("Recall"), "eTaP_mean_sd": ms("eTaP"), "eTaR_mean_sd": ms("eTaR"),
               "Scen_mean_sd": ms("Scenario-Recall")}
        out_rows.append(row)
        md.append(f"| {method} | {ds} | {row['seeds']} (n={row['n']}) | {row['F1_mean_sd']} | {row['eTaF1_mean_sd']} | {row['Prec_mean_sd']} | {row['Rec_mean_sd']} | {row['eTaP_mean_sd']} | {row['eTaR_mean_sd']} | {row['Scen_mean_sd']} |")

tab = os.path.join(REL, "experiments", "tables")
with open(os.path.join(tab, "repeat_summary.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["method", "dataset", "n", "seeds", "F1_mean_sd", "eTaF1_mean_sd", "Prec_mean_sd", "Rec_mean_sd", "eTaP_mean_sd", "eTaR_mean_sd", "Scen_mean_sd"])
    w.writeheader(); w.writerows(out_rows)
open(os.path.join(tab, "repeat_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("repeat summary rows", len(out_rows))
