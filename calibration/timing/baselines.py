"""Re-score the three comparators on the archived, gain-scaled inputs and teacher traces."""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import lfilter
HOME=Path.cwd().parents[1]
sys.path.insert(0,str(HOME/'simulation'))
from simulation import track
OUT=Path(__file__).resolve().parent
SYN=HOME/'emulation/data'
REAL=HOME/'schalk/prepared'
PARAMS=np.loadtxt(HOME/'results/synthetic-calibration.csv',delimiter=',',skiprows=1,usecols=(1,2,3,4,5))
TAUS=(.125,.5,2.,8.)
def evaluate(job):
    real,i=job
    root=REAL if real else SYN
    tag='real' if real else 'syn'
    f=OUT/f'{tag}-{i}.npz'
    if f.exists():return
    x=np.load(root/f'x{i}.npy',mmap_mode='r')
    y=np.load(root/f'y{i}.npy',mmap_mode='r')
    meta=json.loads((root/f'meta{i}.json').read_text()) if real else {}
    p=np.median(PARAMS if real else np.delete(PARAMS,i,0),axis=0)
    errors=np.zeros(7);den=np.zeros(2)
    for c,row in enumerate(x):
        ref=y[c].astype(float)
        den+=np.square(ref-ref.mean(1)[:,None]).sum(1)
        start=0
        for n in meta.get('lengths',[len(row)]):
            sl=slice(start,start+n); start+=n
            a=row[sl].astype(float); lag=np.r_[0.,a[:-1]]
            tf,ta=ref[:,sl]
            pf,pa=track(a,120,p,True)
            errors[:3]+=[np.sum((pf-tf)**2),np.sum((pa-ta)**2),np.sum((np.hypot(a,lag)-ta)**2)]
            for j,tau in enumerate(TAUS):
                q=np.exp(-1/(120*tau))
                power=lfilter([1-q],[1,-q],(a*a+lag*lag)/2)
                cross=lfilter([1-q],[1,-q],a*lag)
                est=np.arccos(np.clip(cross/(power+1e-10),-1,1))*120/(2*np.pi)
                errors[3+j]+=np.sum((est-tf)**2)
        assert start==len(row)
    idx=[0,1,1,0,0,0,0]
    rmse=np.sqrt(errors/x.size);rmse[[1,2]]/=meta.get('gain',1)
    np.savez(f,nmse=errors/den[idx],rmse=rmse,den=den,params=p)
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:list(pool.map(evaluate,[(False,i) for i in range(100)]+[(True,i) for i in range(1,110)]))
