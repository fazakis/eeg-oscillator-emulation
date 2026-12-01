from concurrent.futures import ProcessPoolExecutor
import os
from prepare import DATA,SOURCE,WORK,features
from simulation import CACHE,generate,calibrate,track,resample,filtered
from fullrate import ground,slope
import numpy as np

def build(d):
    done=DATA/f'done{d}'
    if done.exists(): return
    if d<20:
        from sweep import prepare as simulate
        from prepare import prepare
        simulate(d)
        prepare(d)
        with np.load(CACHE/f'rep-{d}.npz') as rep:
            np.savez(DATA/f'ref{d}.npz',slopes=rep['slopes'][:2],params=rep['params'])
    else:
        eeg=generate(d)
        x=resample(filtered(eeg,6,14,5),120)
        pars=calibrate(x,120,42000+d)
        teacher=np.array([track(row,120,pars,True) for row in x])
        assert np.isfinite(teacher).all()
        ref=np.stack([ground(d,120),np.array([[slope(t,120) for t in ch] for ch in teacher]).T])
        np.savez(DATA/f'ref{d}.npz',slopes=ref,params=pars)
        np.save(DATA/f'x{d}.npy',x.astype('f4'))
        target=teacher.astype('f4')
        np.save(DATA/f'y{d}.npy',target)
        rng=np.random.default_rng(91000+d)
        rows=[];labels=[]
        for ch,row in enumerate(x):
            idx=rng.choice(len(row),160,replace=False)
            rows.append(features(row)[idx]);labels.append(target[ch][:,idx].T)
        np.savez(DATA/f'train{d}.npz',x=np.concatenate(rows),y=np.concatenate(labels))
    done.touch()
    print('Ready',d,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(14) as pool: list(pool.map(build,range(100)))
