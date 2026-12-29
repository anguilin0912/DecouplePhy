import gzip,json,subprocess,tempfile,os,numpy as np
paths={
 1:'/root/work/runs/lstm_swat_test/SWaT/seed1/SWaT.state.gz',
 2:'/root/work/runs/lstm5/SWaT/seed2/SWaT.state.gz',
 3:'/root/work/runs/lstm5/SWaT/seed3/SWaT.state.gz',
 4:'/root/work/runs/lstm5/SWaT/seed4/SWaT.state.gz',
 5:'/root/work/runs/lstm5/SWaT/seed5/SWaT.state.gz',
}
attacks='/root/work/DecouplePhy-main/datasets/SWaT/attacks.json'
for seed,p in paths.items():
    rows=[]
    with gzip.open(p,'rt') as f:
        for line in f:
            r=json.loads(line); rows.append(r)
    scores=[]
    for r in rows:
        s=0.0
        for k,v in r.get('scores',{}).items():
            if k!='Any': s=float(v); break
        scores.append(s)
    t=float(np.quantile(scores,0.93))
    out=tempfile.NamedTemporaryFile(suffix='.gz',delete=False).name
    with gzip.open(out,'wt') as fo:
        for r,s in zip(rows,scores):
            p_=s>t; r['ids']=bool(p_)
            for kk in list(r.get('alerts',{}).keys()): r['alerts'][kk]=bool(p_)
            fo.write(json.dumps(r)+'\n')
    res=out+'.json'
    subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out],stdout=subprocess.DEVNULL,check=True)
    j=json.load(open(res))
    print('seed',seed,'t',round(t,5),{k:round(j[k]*100,2) for k in ['Precision','Recall','F1','eTaP','eTaR','eTaF1']}, 'Scen',round(j['Detected-Scenarios-Percent']*100,1),flush=True)
    os.unlink(out); os.unlink(res)
