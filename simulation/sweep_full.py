"""Primary factorial run: full-rate fits and separate 60-second calibration."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import csv,os
from simulation import *
from fullrate import correlations
from sweep import prepare

def run_setting(job):
    d,lo,hi,order=job
    name=CACHE/f'full-{d}-{lo}-{hi}-{order}.csv'
    if name.exists(): return
    data=np.load(CACHE/f'eeg-{d}.npy',mmap_mode='r')
    filtered_data=filtered(data,lo,hi,order)
    rows=[]
    for fs in (30,60,90,120):
        raw=resample(filtered_data,fs)
        for standardized in (0,1):
            y=standardize(raw) if standardized else raw
            if (lo,hi,order,fs,standardized)==(6,14,5,120,0):
                pre=np.load(CACHE/f'rep-{d}.npz')
                pars=pre['params']; corr=pre['corr']
            else:
                # The same seeded optimizer initialization for all conditions
                # within a dataset prevents seed changes masquerading as effects.
                pars=calibrate(y,fs,42000+d)
                corr=correlations(d,y,fs,pars)
            rows.append([d,lo,hi,order,fs,standardized,*corr.ravel(),*pars])
    with name.with_suffix('.tmp').open('w') as f: csv.writer(f).writerows(rows)
    name.with_suffix('.tmp').replace(name)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=int(os.environ.get('THREADS',20))) as pool:
        list(pool.map(prepare,range(20)))
        jobs=product(range(20),(6,7,8),(12,13,14),(2,3,4,5))
        for i,_ in enumerate(pool.map(run_setting,jobs)):
            if i%18==0: print('Completed filter blocks:',i+1,flush=True)
