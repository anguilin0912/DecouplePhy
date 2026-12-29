#!/usr/bin/env python3
import gzip, json, subprocess, tempfile, os, sys
state='/root/work/runs/expert_swat_test/SWaT/seed1/out.gz'
attacks='/root/work/DecouplePhy-main/datasets/SWaT/attacks.json'
rows=[]; alerts=[]
with gzip.open(state,'rt') as f:
    for line in f:
        r=json.loads(line); rows.append(r); alerts.append(bool(r.get('ids')))
import numpy as np
a=np.array(alerts)
for k,m in [(2,2),(3,2),(3,3)]:
    c=np.convolve(a.astype(int),np.ones(k,dtype=int),mode='full')[:len(a)]
    pred=c>=m
    out=tempfile.NamedTemporaryFile(suffix='.gz',delete=False).name
    with gzip.open(out,'wt') as f:
        for r,p in zip(rows,pred):
            r['ids']=bool(p)
            for kk in list(r.get('alerts',{}).keys()): r['alerts'][kk]=bool(p)
            f.write(json.dumps(r)+'\n')
    res=out+'.json'
    subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out],stdout=subprocess.DEVNULL,check=True)
    j=json.load(open(res))
    print(f'k={k} m={m} F1={j["F1"]*100:.2f} eTaF1={j["eTaF1"]*100:.2f} P={j["Precision"]*100:.2f} R={j["Recall"]*100:.2f}',flush=True)
    os.unlink(out); os.unlink(res)
