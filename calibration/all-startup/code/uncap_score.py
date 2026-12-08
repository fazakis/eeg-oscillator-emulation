from base import *
from scipy.io import savemat
import sys
sys.path.insert(0,str(Path('../endpoint-stability/code').resolve()))
from score import trace
def work(id):
 i,x,y,m,lens=paths(id);pars=[];wins=[]
 for key in ('first','second'):
  if not Path(f'inputs/{id}_{key}.mat').exists():return
  fits=np.stack([np.loadtxt(f'fits/fit_{id}_{key}_{j}.csv',delimiter=',') for j in range(1,16)])
  assert np.isfinite(fits[:,12]).any()
  w=fits[np.nanargmin(fits[:,12])];p=w[6:11].copy()
  pars.append(p);wins.append(w)
  savemat(f'checks/{id}_{key}.mat',dict(p=p,J=w[12]))
 out=np.zeros((2,x.shape[1]//120));den=np.zeros(2);den0=den.copy();nco=0
 for c,row in enumerate(x):
  trimmed=[];untrim=[]
  for j,(a,b) in enumerate(bounds(lens)):
   raw=row[a:b].astype('d');ref=trace(raw,pars[0]);alt=trace(raw,pars[1])
   assert np.isfinite(ref).all() and np.isfinite(alt).all()
   out[:,a//120:b//120]+=[squares(z) for z in ref-alt]
   if j:untrim.append(ref);trimmed.append(ref[:,600:])
  for acc,ls in ((den,trimmed),(den0,untrim)):
   v=np.concatenate(ls,axis=1);v-=v.mean(1)[:,None];acc+=np.einsum('ot,ot->o',v,v)
 save(id,'UncappedRetest',sse=out,own_den=den,own_den0=den0,wins=np.stack(wins))
if __name__=='__main__':work(sys.argv[1])
