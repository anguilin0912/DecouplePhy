import os, tarfile
base='/root/work'
out='/root/work/code_release.tar.gz'
includes=[]
# repo code
for rel in ['DecouplePhy-main/code','DecouplePhy-main/config','DecouplePhy-main/results','DecouplePhy-main/ablation']:
    p=os.path.join(base,rel)
    if os.path.exists(p): includes.append(rel)
# root files in DecouplePhy-main
for fn in os.listdir(os.path.join(base,'DecouplePhy-main')):
    p=os.path.join(base,'DecouplePhy-main',fn)
    if os.path.isfile(p) and fn.lower().endswith(('.py','.pdf','.json','.txt')) and (fn.startswith(('Appendix','RCA','Figure','eval_','plot_','run-'))):
        includes.append(os.path.join('DecouplePhy-main',fn))
# top-level scripts
for fn in os.listdir(base):
    if fn in ['run_ids_seed.py','analyze_events.py','stats_analysis.py','point_threshold_sweep.py','threshold_sweep.py','summarize_results.py','per_event_compare.py','window_filter_sweep.py','event_ids.py']:
        includes.append(fn)
for fn in os.listdir(base):
    if fn.startswith('queue_') and fn.endswith('.sh'):
        includes.append(fn)
with tarfile.open(out,'w:gz') as tf:
    for rel in sorted(includes):
        p=os.path.join(base,rel)
        if os.path.isdir(p):
            for dp,dns,fns in os.walk(p):
                dns[:] = [d for d in dns if d not in ('__pycache__','.ipynb_checkpoints','.idea')]
                for f in fns:
                    if f.endswith(('.pyc','.model','.state.gz','.out.gz')): continue
                    fp=os.path.join(dp,f)
                    tf.add(fp, arcname=os.path.relpath(fp,base))
        elif os.path.isfile(p):
            if os.path.getsize(p) < 20*1024*1024:
                tf.add(p, arcname=rel)
print('size',os.path.getsize(out))
