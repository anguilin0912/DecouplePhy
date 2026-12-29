#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import gzip, json, sys, numpy as np

state = sys.argv[1]
scores = []
labels = []
with gzip.open(state, 'rt') as f:
    for line in f:
        r = json.loads(line)
        s = 0.0
        for k, v in r.get('scores', {}).items():
            if k != 'Any':
                s = float(v)
                break
        scores.append(s)
        labels.append(str(r.get('malicious', False)).lower() not in ('false', '0', '', 'none'))
scores = np.array(scores)
labels = np.array(labels)
print('n', len(scores), 'positive', labels.sum(), 'score range', scores.min(), scores.max())
for q in [0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
    t = np.quantile(scores, q)
    pred = scores > t
    tp = np.sum(pred & labels); fp = np.sum(pred & ~labels); fn = np.sum(~pred & labels)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print(f'q={q:.3f} t={t:.4f} P={prec*100:.2f} R={rec*100:.2f} F1={f1*100:.2f} alarms={pred.sum()}')
