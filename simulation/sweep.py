"""Full factorial, checkpointed by dataset and filter. Set THREADS if needed."""
import csv
import os
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from simulation import *

def prepare(d):
    if not (CACHE/f'truth-{d}.npy').exists(): generate(d)
    if not (CACHE/f'rep-{d}.npz').exists(): representative(d)

def grid(job):
    d,lo,hi,order=job
    target=CACHE/f'grid-{d}-{lo}-{hi}-{order}.csv'
    if target.exists(): return
    data=np.load(CACHE/f'eeg-{d}.npy',mmap_mode='r')
    truth=np.load(CACHE/f'truth-{d}.npy')
    subset=filtered(data,lo,hi,order)
    base=np.load(CACHE/f'rep-{d}.npz')['params']
    rows=[]
    for fs in (30,60,90,120):
        raw=resample(subset,fs)
        for zscore in (False,True):
            y=standardize(raw) if zscore else raw
            # Freeze the per-dataset calibration when testing preprocessing:
            # re-express covariance in standardized units for the z-scored input.
            par=base.copy()
            if zscore: par[[0,1,4]]/=np.mean(raw[:,:60*fs]**2)
            if (lo,hi,order,fs,zscore)==(6,14,5,120,False):
                corr=np.load(CACHE/f'rep-{d}.npz')['corr']
            else:
                corr,_,_=measure(y,fs,par,truth,full=False)
            rows.append([d,lo,hi,order,fs,int(zscore),*corr.ravel()])
    with target.with_suffix('.tmp').open('w') as f:
        csv.writer(f).writerows(rows)
    target.with_suffix('.tmp').replace(target)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('THREADS',14))) as ex:
        list(ex.map(prepare,range(1,20)))
        list(ex.map(grid,product(range(20),(6,7,8),(12,13,14),(2,3,4,5))))
