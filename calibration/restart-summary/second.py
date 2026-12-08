from pathlib import Path
import sys
sys.path.insert(0,str(Path('../retest-proxies').resolve()))
# prior path in instrumented module is relative to CWD, as is gain.so.
import os
out=Path('rows').resolve();os.chdir('../retest-proxies')
from run import paths,prior,trace,bounds,np,ProcessPoolExecutor
def gain(i):
 case=f'S{i:03}';_,x,_,_,lens=paths(case)
 p=np.load(prior/f'bins/{case}-UncappedRetest.npz')['wins'][1,6:11].copy()
 assert np.isfinite(p).all()
 v=np.empty((x.shape[0],sum(l-600 for l in lens[1:])))
 for c in range(len(x)):
  off=0
  for j,(a,b) in enumerate(bounds(lens)):
   if j==0:continue
   _,g=trace(x[c,a:b].astype('d'),p,c==0 and j==1);n=b-a-600;v[c,off:off+n]=g[600:];off+=n
  assert off==v.shape[1]
 assert np.isfinite(v).all() and np.min(v)>=0 and np.max(v)<=1
 (out/f'{case}.txt').write_text(str(np.median(v)))
if __name__=='__main__':
 with ProcessPoolExecutor(10) as pool:list(pool.map(gain,range(1,110)))
