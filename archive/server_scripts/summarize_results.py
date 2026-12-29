#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob, json, os, statistics, collections

rows = collections.defaultdict(list)
for f in glob.glob('/root/work/runs/*/*/seed*/metrics.json'):
    parts = f.split('/')
    tag = parts[4]
    ds = parts[5]
    seed = parts[6]
    try:
        j = json.load(open(f))
    except Exception:
        continue
    rows[(tag, ds)].append((seed, j))

for (tag, ds), items in sorted(rows.items()):
    print(f'== {tag} / {ds} (n={len(items)})')
    for k in ['Precision', 'Recall', 'F1', 'eTaP', 'eTaR', 'eTaF1']:
        vals = [x[1][k] for x in items if k in x[1]]
        if vals:
            print(f'  {k}: mean={statistics.mean(vals)*100:.2f} std={statistics.stdev(vals)*100:.2f}' if len(vals) > 1 else f'  {k}: {vals[0]*100:.2f}')
    print('  seeds:', ','.join(sorted(x[0] for x in items)))
