from pathlib import Path
import sys,json
import numpy as np
from scipy.io import savemat,loadmat
sch=Path.cwd().parents[1]/'schalk'
sys.path.insert(0,str(sch/'code'))
from common import read_run
from features import preprocess
syn=Path.cwd().parents[1]/'emulation/data'
for i in [*range(1,110,12),21000,21025,21050,21075,21099]:
    if len(sys.argv)>1 and i not in set(map(int,sys.argv[1:])): continue
    if i<110:
        name=f'S{i:03}'
        meta=json.loads((sch/f'prepared/meta{i}.json').read_text())
        raw,lab,fs=read_run(i,3)
        with np.load(sch/f'ica/{i:03}.npz') as d:
            sel=meta['selected']
            if sel: raw-=d['mix'][:,sel]@(d['unmix'][sel]@(raw-d['mu'][:,None]))
        y=preprocess(raw[:,:60*fs],fs).astype('d')*meta['gain']
        p=np.array(meta['params'])

    else:
        name=str(i)
        y=np.load(syn/f'x{i-21000}.npy',mmap_mode='r')[:,:7200].astype('d')
        p=np.load(syn/f'ref{i-21000}.npz')['params']
    assert np.isclose(np.mean(y*y),p[0],rtol=1e-12)
    rng=np.random.default_rng(20261207+i)
    starts=[]
    for level in [0,2,3,5,7]*3:
        ratio=10**(level+rng.uniform(-.25,.25))
        r=p[0]*10**rng.uniform(-1,1)
        pin=p[4]*10**rng.uniform(-1,1)
        starts.append(np.maximum([1e-7,1e-8,1e-7,1e-7,1e-5],[r,r*ratio,p[2]*rng.uniform(.8,1.2),p[3]*10**rng.uniform(-1,1),pin]))
    savemat(f'inputs/{name}.mat',dict(ytr=y,bounded=p,starts=np.array(starts)))
