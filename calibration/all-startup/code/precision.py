from base import *
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path.insert(0,str(Path.cwd().parents[1]/'simulation'))
from simulation import track
P=np.stack([np.load(S/f'data/ref{i}.npz')['params'] for i in range(100)])
def work(id):
 idx,x,y,m,lens=paths(id);den=np.load(f'bins/{id}-den.npz');p2=den['p2'];p0=np.array(m['params']) if m else P[idx];fixed=np.median(P if m else np.delete(P,idx,axis=0),axis=0)
 # [archived reference, double reference] x [fixed, retest, reference quantization floor] x outputs
 se=np.zeros((2,3,2));dend=np.zeros(2)
 for c in range(len(x)):
  pieces=[]
  for j,(a,b) in enumerate(bounds(lens)):
   if m and j==0:continue
   trim=600 if m else 14400
   row=x[c,a:b].astype('d')
   ref=np.array(track(row,120,p0,True))[:,trim:]
   ref32=y[c,:,a+trim:b].astype('d')
   alt=np.array(track(row,120,p2,True))[:,trim:]
   model=np.array(track(row,120,fixed,True))[:,trim:]
   for k,r in enumerate((ref32,ref)):
    for l,v in enumerate((model,alt,ref)):
     delta=v-r;se[k,l]+=np.einsum('ot,ot->o',delta,delta)
   pieces.append(ref)
  v=np.concatenate(pieces,axis=1);v-=v.mean(1)[:,None];dend+=np.einsum('ot,ot->o',v,v)
 save(id,'Precision',sse=se,den_double=dend)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:list(pool.map(work,ids))
