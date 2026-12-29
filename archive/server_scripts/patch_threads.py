import os
base='/root/work/DecouplePhy-main/code/ipal-ids-framework/ids'
files=['GDN/GDN.py','LSTMAEOCSVM/LSTMAEOCSVM.py','PCGAT/PCGAT.py','ITransformer/ITransformer.py']
for rel in files:
    p=os.path.join(base,rel)
    s=open(p,encoding='utf-8').read()
    old='    def load_trained_model(self):\n'
    if old in s and 'torch.set_num_threads(1)' not in s:
        new=old+'        if HAS_TORCH:\n            torch.set_num_threads(1)\n'
        s=s.replace(old,new,1)
        open(p,'w',encoding='utf-8').write(s)
        print('patched',rel)
    else:
        print('skip',rel)
# patch runner: set live env threads=1
rp='/root/work/run_ids_seed.py'
s=open(rp,encoding='utf-8').read()
if 'OMP_NUM_THREADS' not in s:
    old='        # live outputs\n        outs = []\n'
    new='        # live outputs (single-threaded: per-state inference with 16 threads is >100x slower)\n        live_env = os.environ.copy()\n        live_env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")\n        outs = []\n'
    s=s.replace(old,new,1)
    s=s.replace('                log,\n            )\n        joined =', '                log,\n                env=live_env,\n            )\n        joined =',1)
    open(rp,'w',encoding='utf-8').write(s)
    print('patched runner')
else:
    print('runner already patched')
