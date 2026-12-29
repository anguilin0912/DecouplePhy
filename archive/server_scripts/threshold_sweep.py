#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import gzip, json, subprocess, os, sys, tempfile

state_file = sys.argv[1]
attacks = sys.argv[2]
scores = []
rows = []
with gzip.open(state_file, 'rt') as f:
    for line in f:
        r = json.loads(line)
        rows.append(r)
        # find IDS score: first non-Any key
        s = 0.0
        for k, v in r.get('scores', {}).items():
            if k != 'Any':
                s = v
                break
        scores.append(float(s))
scores = sorted(scores)
print('n', len(scores), 'min', scores[0], 'max', scores[-1])
for q in [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]:
    t = scores[min(len(scores)-1, int(q*len(scores)))]
    out = tempfile.NamedTemporaryFile(suffix='.gz', delete=False).name
    with gzip.open(out, 'wt') as f:
        for r, s in zip(rows, [0]*len(rows)):
            pass
    # reread scores in order
    scs=[]
    with gzip.open(state_file,'rt') as f:
        for line in f:
            r=json.loads(line)
            sv=0.0
            for k,v in r.get('scores',{}).items():
                if k!='Any': sv=float(v); break
            scs.append(sv)
    with gzip.open(out, 'wt') as f:
        for r, sv in zip(rows, scs):
            alert = sv > t
            r['ids'] = alert
            if 'alerts' in r:
                for k in list(r['alerts'].keys()):
                    r['alerts'][k] = alert
            f.write(json.dumps(r) + '\n')
    res = out + '.json'
    subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out], check=True, stdout=subprocess.DEVNULL)
    j = json.load(open(res))
    print(f'q={q} t={t:.4f} F1={j["F1"]*100:.2f} eTaF1={j["eTaF1"]*100:.2f} Prec={j["Precision"]*100:.2f} Rec={j["Recall"]*100:.2f}')
    os.unlink(out); os.unlink(res)
