from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from features import features
SOURCE=Path(__file__).resolve().parents[2]/'simulation'
sys.path.insert(0,str(SOURCE))
from simulation import CACHE,track,filtered,resample
WORK=Path(__file__).resolve().parent
DATA=WORK.parent/'data'
DATA.mkdir(exist_ok=True)

def prepare(d):
    eeg=np.load(CACHE/f'eeg-{d}.npy',mmap_mode='r')
    x=resample(filtered(eeg,6,14,5),120)
    pars=np.load(CACHE/f'rep-{d}.npz')['params']
    target=np.array([track(row,120,pars,True) for row in x],dtype='f4')
    np.save(DATA/f'x{d}.npy',x.astype('f4'))
    np.save(DATA/f'y{d}.npy',target)
    rng=np.random.default_rng(91000+d)
    predictors=[]; labels=[]
    for ch,row in enumerate(x):
        idx=rng.choice(len(row),160,replace=False)
        predictors.append(features(row)[idx])
        labels.append(target[ch][:,idx].T)
    np.savez(DATA/f'train{d}.npz',x=np.concatenate(predictors),y=np.concatenate(labels))
    print('prepared',d,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool: list(pool.map(prepare,range(20)))
