import os, tarfile
root='/root/work/runs'
out='/root/work/experiment_artifacts.tar.gz'
keep={'metrics.json','results.json','config.json','run.log'}
files=[]
for dp,dns,fns in os.walk(root):
    # skip giant / irrelevant? keep all
    for fn in fns:
        if fn in keep:
            files.append(os.path.join(dp,fn))
files.sort()
with tarfile.open(out,'w:gz') as tf:
    for f in files:
        tf.add(f, arcname=os.path.relpath(f,'/root/work'))
print('files',len(files),'size',os.path.getsize(out))
