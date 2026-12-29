# -*- coding: utf-8 -*-
"""Build the BATADAL overlap table used for the 'two batches of 5' claim."""
import csv
from pathlib import Path

TABLES = Path(__file__).resolve().parent
rows = list(csv.DictReader((TABLES / "paper_table_scenario_recall.csv").open(encoding="utf-8-sig")))
first = list(csv.DictReader((TABLES / "paper_table_first_alarm_advance.csv").open(encoding="utf-8-sig")))
recall_ids = {int(r["scenario"]) for r in rows if r["dataset"] == "BATADAL" and float(r["delta"]) > 0.05}
alarm_ids = {int(r["attack_id"]) for r in first}
all_ids = list(range(1, 15))
out = TABLES / "paper_table_batadal_overlap.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["attack_id", "recall_gain_gt_5pp", "first_alarm_advanced", "overlap"])
    for i in all_ids:
        w.writerow([i, int(i in recall_ids), int(i in alarm_ids), int(i in recall_ids and i in alarm_ids)])
print("recall_gain>5pp:", sorted(recall_ids))
print("first_alarm_advanced:", sorted(alarm_ids))
print("overlap:", sorted(recall_ids & alarm_ids))
print("wrote", out)
