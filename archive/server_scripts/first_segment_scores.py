#!/usr/bin/env python3
import gzip, json, sys, numpy as np
state=sys.argv[1]
n=int(sys.argv[2]) if len(sys.argv)>2 else 20000
sc=[]; lab=[]; ts=[]
with gzip.open(state,'rt') as f:
    for i,line in enumerate(f):
        r=json.loads(line)
        s=0.0
        for k,v in r.get('scores',{}).items():
            if k!='Any': s=float(v); break
        sc.append(s); lab.append(bool(r.get('malicious',False))); ts.append(r.get('timestamp'))
        if i+1>=n: break
sc=np.array(sc); lab=np.array(lab)
print('first',n,'normal ratio',(~lab).mean(),'score quantiles',[round(float(np.quantile(sc,q)),4) for q in [0.5,0.9,0.95,0.99,0.995,0.999]],'max',sc.max())
