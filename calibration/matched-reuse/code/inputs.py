import sys
from pathlib import Path
import numpy as np
from scipy.io import savemat,loadmat
syn=Path.cwd().parents[1]/'emulation/data'
for i in range(21000,21100):
    if len(sys.argv)>1 and i not in set(map(int,sys.argv[1:])): continue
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

    old=Path('../octave-audit/inputs')/f'{name}.mat'
    if old.exists():
        a=loadmat(old)
        assert np.array_equal(a['starts'],starts) and np.array_equal(a['ytr'],y)
        for k in range(1,16):
            dst=Path(f'fits/fit_{name}_{k}.csv')
            dst.write_bytes((Path('../octave-audit/results')/dst.name).read_bytes())
