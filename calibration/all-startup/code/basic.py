from base import *
from scipy.signal import lfilter
from scipy.io import loadmat
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path.insert(0,str(Path.cwd().parents[1]/'simulation'))
from simulation import track,calibrate
P=np.stack([np.load(S/f'data/ref{i}.npz')['params'] for i in range(100)])
def work(id):
 idx,x,y,m,lens=paths(id);real=bool(m);key=f'{id}_second'
 has=(not real) or Path(f'inputs/{key}.mat').exists()
 v=loadmat(f'inputs/{key}.mat')['ytr'] if real and has else x[:,7200:14400].astype('d')
 p2=calibrate(v,120,42000+idx) if has else None
 capped=np.array(m['params']) if real else P[idx];fixed=np.median(P if real else np.delete(P,idx,axis=0),axis=0)
 names=['Fixed','Proxy']+(['CappedRetest'] if has else [])
 out={n:np.zeros((2,x.shape[1]//120)) for n in names}
 # Preserve sums and sums of squares per electrode for Eq.6 and each exact scope.
 ts=np.concatenate([np.arange(l//120) for l in lens]);run=np.repeat(np.arange(len(lens)),np.array(lens)//120)
 paired=run>0 if real else ts>=120
 masks={**{f't{t}':ts>=t for t in (0,2,5,10)},'early':ts<5,'matched':paired&(ts>=5),'matched0':paired}
 den={k:np.zeros(2) for k in masks};samples={k:int(mask.sum()*120*x.shape[0]) for k,mask in masks.items()}
 lagdecay=np.exp(-1/240)
 for c in range(x.shape[0]):
  yc=y[c].astype('d')
  for k,mask in masks.items():
   part=yc.reshape(2,-1,120)[:,mask,:].reshape(2,-1);vv=part-part.mean(1)[:,None];den[k]+=np.einsum('ot,ot->o',vv,vv)
  for a,b in bounds(lens):
   row=x[c,a:b].astype('d');lag=np.r_[0.,row[:-1]];sl=slice(a//120,b//120)
   power=lfilter([1-lagdecay],[1,-lagdecay],(row*row+lag*lag)/2)
   cross=lfilter([1-lagdecay],[1,-lagdecay],row*lag)
   proxy=np.stack([np.arccos(np.clip(cross/(power+1e-10),-1,1))*120/(2*np.pi),np.hypot(row,lag)])
   q=np.array(track(row,120,fixed,True))
   for n,e in [('Fixed',q-yc[:,a:b]),('Proxy',proxy-yc[:,a:b])]:
    out[n][:,sl]+=[squares(z) for z in e]
   if has:
    ref=np.array(track(row,120,capped,True));alt=np.array(track(row,120,p2,True))
    assert np.array_equal(ref.astype('f4'),y[c,:,a:b]);out['CappedRetest'][:,sl]+=[squares(z) for z in alt-ref]
 for name,data in out.items():save(id,name,sse=data)
 save(id,'den',**den,**{'N'+k:v for k,v in samples.items()},p2=p2 if has else [],lens=lens)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:list(pool.map(work,ids))
