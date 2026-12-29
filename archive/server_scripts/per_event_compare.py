#!/usr/bin/env python3
import gzip, json
attacks=json.load(open('/root/work/DecouplePhy-main/datasets/BATADAL/attacks.json',encoding='utf-8'))
files={
 'full':'/root/work/runs/reps5/BATADAL/seed1/BATADAL.state.gz',
 'track1':'/root/work/runs/abl_track1_batadal/BATADAL/seed1/BATADAL.state.gz',
 't2only':'/root/work/runs/abl_t2only_batadal/BATADAL/seed1/BATADAL.state.gz',
 'maxlen0':'/root/work/runs/abl_maxlen0_batadal/BATADAL/seed1/BATADAL.state.gz',
}
data={}
for name,p in files.items():
    ts=[]; al=[]
    with gzip.open(p,'rt') as f:
        for line in f:
            r=json.loads(line); ts.append(r['timestamp']); al.append(bool(r.get('ids')))
    data[name]=(ts,al)
for ev in attacks:
    row=[ev['id']]
    for name,(ts,al) in data.items():
        idx=[i for i,t in enumerate(ts) if ev['start']<=t<=ev['end']]
        det=any(al[i] for i in idx) if idx else False
        first=next((ts[i]-ev['start'] for i in idx if al[i]),None)
        row.append(f'{name}:{int(det)}/{first}' if det else f'{name}:0/-')
    print(ev['id'], ev['attack_point'][0].split(';')[-1], ' '.join(row))
