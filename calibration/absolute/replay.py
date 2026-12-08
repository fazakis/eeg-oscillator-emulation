from pathlib import Path
import numpy as np,sys,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
root=Path.cwd().parents[1]
base=root/'calibration/all-startup'
sys.path.insert(0,str(base/'code'))
from base import paths,bounds,S
sys.path.insert(0,str(root/'simulation'))
from simulation import track
ptr=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS')
fun=ct.CDLL(str(base/'code/trace.so')).trace
fun.argtypes=[ptr,ptr,ct.c_int,ptr,ptr];fun.restype=None
fixed=np.median([np.load(S/f'data/ref{i}.npz')['params'] for i in range(100)],axis=0)
def sums(v):
 return (v*v).reshape(-1,120).sum(1)
def replay(i):
 id=f'S{i:03}'; dest=Path(f'rows/{id}.npz')
 idx,x,y,m,lens=paths(id)
 uc=np.load(base/f'bins/{id}-UncappedRetest.npz')['wins'][0,6:11].copy()
 out=np.zeros((4,sum(lens)//120))
 for j,(a,b) in enumerate(bounds(lens)):
  if j==0: continue
  seg=out[:,a//120:b//120]
  for c in range(len(x)):
   row=x[c,a:b].astype('d')
   f=track(row,120,fixed,True)[0]
   cap=track(row,120,m['params'],True)[0]
   assert np.array_equal(cap.astype('f4'),y[c,0,a:b])
   ref=np.empty_like(row);fun(uc,row,len(row),ref,np.empty_like(row))
   for k,v in enumerate([cap-cap.astype('f4'),ref-ref.astype('f4'),f-cap,f-ref]):
    seg[k]+=sums(v)
 np.savez(dest,se=out)
if __name__=='__main__':
 with ProcessPoolExecutor(12) as pool:list(pool.map(replay,range(1,110)))
