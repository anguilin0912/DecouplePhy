#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-attack detection / alarm statistics from IPAL output state.gz."""
import gzip, json, sys, statistics

def load_state(path):
    rows = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            rows.append((r.get('timestamp'), bool(r.get('ids')), r.get('scores', {})))
    return rows

def analyze(state_path, attacks_path, grace=0):
    rows = load_state(state_path)
    ts = [r[0] for r in rows]
    alarms = [r[1] for r in rows]
    # find ids score key per row
    score_keys = set()
    for _, _, sc in rows[:5]:
        for k in sc:
            if k != 'Any':
                score_keys.add(k)
    score_key = sorted(score_keys)[0] if score_keys else None
    attacks = json.load(open(attacks_path, encoding='utf-8'))
    events = []
    for ev in attacks:
        start, end = ev['start'], ev['end']
        idxs = [i for i, t in enumerate(ts) if start <= t <= end + grace]
        det = any(alarms[i] for i in idxs) if idxs else False
        first = None
        for i in idxs:
            if alarms[i]:
                first = ts[i] - start
                break
        events.append({
            'id': ev.get('id'),
            'start': start,
            'end': end,
            'duration': end - start,
            'n_points': len(idxs),
            'n_attack_points': len(ev.get('attack_point', [])),
            'detected': det,
            'first_alarm_delay': first,
            'n_alarms': sum(1 for i in idxs if alarms[i]),
        })
    # overall point confusion
    # load malicious labels from output rows? We only stored ids; use malicious from rows separately
    # recompute with malicious
    labels = []
    with gzip.open(state_path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            labels.append(str(r.get('malicious', False)).lower() not in ('false', '0', '', 'none'))
    tp = sum(1 for a, m in zip(alarms, labels) if a and m)
    fp = sum(1 for a, m in zip(alarms, labels) if a and not m)
    fn = sum(1 for a, m in zip(alarms, labels) if not a and m)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        'events': events,
        'overall': {'tp': tp, 'fp': fp, 'fn': fn, 'precision': prec, 'recall': rec, 'f1': f1},
        'score_key': score_key,
    }

if __name__ == '__main__':
    state_path, attacks_path = sys.argv[1], sys.argv[2]
    out = analyze(state_path, attacks_path)
    print(json.dumps(out, ensure_ascii=False, indent=1))
