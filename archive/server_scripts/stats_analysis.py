#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired significance analysis from IPAL state files."""
import gzip, json, sys, numpy as np
from scipy.stats import binomtest

def load(path):
    ts=[]; al=[]; lab=[]
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line)
            ts.append(r.get('timestamp'))
            al.append(bool(r.get('ids')))
            lab.append(str(r.get('malicious',False)).lower() not in ('false','0','','none'))
    return np.array(ts), np.array(al), np.array(lab)

def f1(al, lab):
    tp=np.sum(al & lab); fp=np.sum(al & ~lab); fn=np.sum(~al & lab)
    p=tp/(tp+fp) if tp+fp else 0.0; r=tp/(tp+fn) if tp+fn else 0.0
    return 2*p*r/(p+r) if p+r else 0.0, p, r

def events(ts, al, attacks):
    out=[]
    for ev in attacks:
        st,en=ev['start'],ev['end']
        idx=np.where((ts>=st)&(ts<=en))[0]
        out.append(any(al[idx]) if len(idx) else False)
    return np.array(out)

def mcnemar(a,b):
    # two paired binary arrays; discordant counts
    b01=np.sum((~a)&b); b10=np.sum(a&(~b))
    n=b01+b10
    if n==0: return 1.0, 0, 0
    p=binomtest(min(b01,b10), n, 0.5).pvalue
    return p, int(b01), int(b10)

def block_boot(al, lab, n_blocks=800, block=120, seed=0):
    rng=np.random.default_rng(seed)
    n=len(al); starts=np.arange(0,n-block+1,block)
    vals=[]
    for _ in range(n_blocks):
        idx=rng.integers(0,len(starts),size=len(starts))
        sel=np.concatenate([np.arange(starts[i],starts[i]+block) for i in idx])
        vals.append(f1(al[sel],lab[sel])[0])
    return np.array(vals)

if __name__=='__main__':
    import argparse, glob, os
    ap=argparse.ArgumentParser()
    ap.add_argument('--attacks',required=True)
    ap.add_argument('--geco',required=True)
    ap.add_argument('--decouple',nargs='+',required=True)
    ap.add_argument('--label',default='BATADAL')
    a=ap.parse_args()
    attacks=json.load(open(a.attacks,encoding='utf-8'))
    ts_g,al_g,lab_g=load(a.geco)
    fg=f1(al_g,lab_g); eg=events(ts_g,al_g,attacks)
    print(f'== {a.label} GeCo F1={fg[0]*100:.2f} P={fg[1]*100:.2f} R={fg[2]*100:.2f} events={eg.sum()}/{len(eg)}')
    evs=[]
    for p in a.decouple:
        ts,al,lab=load(p)
        fd=f1(al,lab); ed=events(ts,al,attacks)
        evs.append(ed)
        pval,b01,b10=mcnemar(eg,ed)
        print(f'{os.path.basename(os.path.dirname(p))}: F1={fd[0]*100:.2f} P={fd[1]*100:.2f} R={fd[2]*100:.2f} events={ed.sum()}/{len(ed)} McNemar_vs_GeCo p={pval:.4g} ({b01},{b10})')
    # bootstrap difference for first decouple vs geco
    ts,al,lab=load(a.decouple[0])
    bg=block_boot(al_g,lab_g,seed=0)
    bd=block_boot(al,lab,seed=1)
    diff=bd-bg
    print(f'bootstrap diff F1 (Decouple-{os.path.basename(os.path.dirname(a.decouple[0]))} - GeCo): mean={diff.mean()*100:.2f} CI95=[{np.quantile(diff,0.025)*100:.2f},{np.quantile(diff,0.975)*100:.2f}] P(diff<=0)={np.mean(diff<=0):.3f}')
