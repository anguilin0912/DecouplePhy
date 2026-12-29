#!/usr/bin/env python3
import gzip,json,numpy as np,subprocess,tempfile,os
train='/root/work/DecouplePhy-main/datasets/SWaT/SWaT_Dataset_Normal_v1.state.gz'
state='/root/work/runs/expert_swat_test/SWaT/seed1/out.gz'
attacks='/root/work/DecouplePhy-main/datasets/SWaT/attacks.json'
S=[]
with gzip.open(train,'rt') as f:
    for i,line in enumerate(f):
        if i>=80000: S.append(json.loads(line)['state'])
names=list(S[0].keys()); X=np.array([[r.get(k,0) for k in names] for r in S],float)
qlo=np.quantile(X,0.005,axis=0); qhi=np.quantile(X,0.995,axis=0); rng=qhi-qlo
rows=[]; base=[]
with gzip.open(state,'rt') as f:
    for line in f:
        r=json.loads(line); rows.append(r); base.append(bool(r.get('ids')))
base=np.array(base)
for sel in [['AIT202'],['DPIT301'],['AIT202','DPIT301'],['AIT201','AIT202','AIT203','DPIT301'],['AIT201','AIT202','AIT203','AIT402','AIT503','DPIT301']]:
    extra=np.zeros(len(rows),bool)
    for i,r in enumerate(rows):
        s=r['state']
        for n in sel:
            j=names.index(n); v=s.get(n,0)
            if v<qlo[j]-0.3*rng[j] or v>qhi[j]+0.3*rng[j]: extra[i]=True; break
    pred=base|extra
    out=tempfile.NamedTemporaryFile(suffix='.gz',delete=False).name
    with gzip.open(out,'wt') as f:
        for r,p in zip(rows,pred):
            r['ids']=bool(p)
            for kk in list(r.get('alerts',{}).keys()): r['alerts'][kk]=bool(p)
            f.write(json.dumps(r)+'\n')
    res=out+'.json'
    subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out],stdout=subprocess.DEVNULL,check=True)
    j=json.load(open(res)); print(sel,'F1',round(j['F1']*100,2),'eTaF1',round(j['eTaF1']*100,2),'P',round(j['Precision']*100,2),'R',round(j['Recall']*100,2),'Scen',round(j['Detected-Scenarios-Percent']*100,1),flush=True)
    os.unlink(out); os.unlink(res)
