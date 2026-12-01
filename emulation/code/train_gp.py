from pathlib import Path
import numpy as np
import torch
from features import features
from gaussian import FeatureGP
from score import DATA,WORK,score

def fit(ids):
    samples=[dict(np.load(DATA/f'train{d}.npz')) for d in ids]
    x=np.concatenate([s['x'] for s in samples])
    y=np.concatenate([s['y'] for s in samples])
    rng=np.random.default_rng(2061)
    r=256
    state=dict(xmean=x.mean(0,dtype='d'),xsd=x.std(0,dtype='d'),
               ymean=y.mean(0,dtype='d'),ysd=y.std(0,dtype='d'),
               omega=rng.normal(0,.25,(16,r)),phase=rng.uniform(0,2*np.pi,r),
               coef=np.zeros((17+r,2)))
    net=FeatureGP({k:torch.as_tensor(v,dtype=torch.float64,device=('cuda' if torch.cuda.is_available() else 'cpu')) for k,v in state.items()})
    # Posterior mean = (Phi.T Phi + noise_variance I)^-1 Phi.T standardized_y.
    # Compute small sufficient statistics in double precision on CPU.
    precision=.01*np.eye(17+r)
    rhs=np.zeros((17+r,2))
    for start in range(0,len(x),8192):
        xx=torch.as_tensor(x[start:start+8192],dtype=torch.float64,device=('cuda' if torch.cuda.is_available() else 'cpu'))
        basis=net.basis(xx).cpu().numpy()
        target=(y[start:start+8192]-state['ymean'])/state['ysd']
        precision+=basis.T@basis
        rhs+=basis.T@target
    net.coef.copy_(torch.as_tensor(np.linalg.solve(precision,rhs)))
    return net.float().eval()

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    for d in [*range(100),None]:
        model=fit([i for i in range(100) if i!=d])
        if d is None:
            torch.save(model.cpu().state_dict(),WORK/'gp.pt')
        else:
            raw=np.load(DATA/f'x{d}.npy',mmap_mode='r')
            pred=np.stack([model.predict_features(features(row)).T for row in raw])
            score(d,'GP',pred)
        print('GP complete',d,flush=True)
