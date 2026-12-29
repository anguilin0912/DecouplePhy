#!/usr/bin/env python3
import gzip, json, sys, subprocess, tempfile, os
state=sys.argv[1]; thr=float(sys.argv[2]); attacks=sys.argv[3]
out=tempfile.NamedTemporaryFile(suffix='.gz',delete=False).name
with gzip.open(state,'rt') as fi, gzip.open(out,'wt') as fo:
    for line in fi:
        r=json.loads(line); s=0.0
        for k,v in r.get('scores',{}).items():
            if k!='Any': s=float(v); break
        p=s>thr
        r['ids']=p
        for kk in list(r.get('alerts',{}).keys()): r['alerts'][kk]=p
        fo.write(json.dumps(r)+'\n')
res=out+'.json'
subprocess.run(['ipal-evaluate','--attacks',attacks,'--output',res,out],stdout=subprocess.DEVNULL,check=True)
j=json.load(open(res))
print({k:round(j[k]*100,2) for k in ['Precision','Recall','F1','eTaP','eTaR','eTaF1']}, 'Scen',round(j['Detected-Scenarios-Percent']*100,2))
os.unlink(out); os.unlink(res)
