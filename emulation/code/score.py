from pathlib import Path
import sys
import numpy as np
WORK=Path(__file__).resolve().parent
DATA=WORK.parent/'data'
RESULTS=WORK.parent/'scores'
RESULTS.mkdir(exist_ok=True)
SOURCE=Path(__file__).resolve().parents[2]/'simulation'
sys.path.insert(0,str(SOURCE))
from fullrate import slope,CACHE

def score(d,name,pred):
    y=np.load(DATA/f'y{d}.npy',mmap_mode='r')
    assert y.shape==pred.shape==(38,2,144000)
    assert np.isfinite(pred).all()
    ref=np.load(DATA/f'ref{d}.npz')['slopes']
    rows=[]
    for ch in range(38):
        for k in range(2):
            v=y[ch,k].astype('d')
            err=np.square(v-pred[ch,k]).sum()
            var=np.square(v-v.mean()).sum()
            rows.append((d,ch,k,err,var,slope(pred[ch,k],120),ref[1,k,ch],ref[0,k,ch]))
    np.save(RESULTS/f'{name}-{d}.npy',np.asarray(rows))
    if d==0:
        np.save(RESULTS/f'{name}-trace.npy',pred[17,:,7200:7440])
