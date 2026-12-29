#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import gzip, json, sys, subprocess, tempfile, os
state=sys.argv[1]; attacks=sys.argv[2]
rows=[]; alerts=[]
with gzip.open(state,'rt') as f:
    for line in f:
        r=json.loads(line); rows.append(r); alerts.append(bool(r.get('ids')))
import numpy as np
alerts=np.array(alerts)
def window_filter(a,k,m):
    # alert at t if at least m violations in last k timesteps
    c=np.convolve(a.astype(int), np.ones(k,dtype=int), mode='full')[:len(a)]
    return c>=m
for k,m in [(1,1),(2,1),(2,2),(3,1),(3,2),(3,3),(5,2),(5,3),(5,4),(10,5)]:
    pred=window_filter(alerts,k,m)
    out=tempfile.NamedTemporaryFile(suffix='.gz',delete=False).name
    with gzip.open(out,'wt') as f:
        for r,p in zip(rows,pred):
            r['ids']=bool(p)
            for kk in list(r.get('alerts',{}).keys()): r['alerts'][kk]=bool(p)
            f.write(json.dumps(r)+'\n')
    res=out+'.json'
    subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out],stdout=subprocess.DEVNULL,check=True)
    j=json.load(open(res))
    print(f'k={k} m={m} F1={j["F1"]*100:.2f} eTaF1={j["eTaF1"]*100:.2f} P={j["Precision"]*100:.2f} R={j["Recall"]*100:.2f} Scen={j["Detected-Scenarios-Percent"]*100:.1f}')
    os.unlink(out); os.unlink(res)
