from pathlib import Path
import sys,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import lfilter
prior=Path('../all-startup')
sys.path.insert(0,str(prior/'code'));from base import paths,bounds,squares
sys.path.insert(0,str(Path.cwd().parents[1]/'simulation'));from simulation import track
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
fun=ct.CDLL(str(Path('gain.so').resolve())).trace
fun.argtypes=[ptr,ptr,ct.c_int,ptr,ptr,ptr];fun.restype=None
orig=ct.CDLL(str((prior/'code/trace.so').resolve())).trace
orig.argtypes=fun.argtypes[:-1];orig.restype=None
def trace(row,p,check):
 z=np.empty((2,len(row)));g=np.empty(len(row))
 fun(p,row,len(row),*z,g)
 if check:
  other=np.empty_like(z);orig(p,row,len(row),*other)
  np.testing.assert_array_equal(other,z)
 return z,g
def run(i):
 id=f'S{i:03}';out=Path(f'rows/{id}.npz')
 if out.exists():return
 _,x,y,m,lens=paths(id);data=lambda n:np.load(prior/f'bins/{id}-{n}.npz')
 d=data('den');u=data('UncappedRetest');pp=u['wins'][:,6:11].copy()
 cap=np.array(m['params']);ret=d['p2']
 nc=len(x);L=sum(lens);duration=np.array(lens)//120
 runid=np.repeat(np.arange(len(lens)),duration)
 t=np.concatenate([np.arange(v) for v in duration]);windows=[(runid>0)&(t<5),(runid>0)&(t>=5),t>=5]
 N=np.array([ms.sum()*nc*120 for ms in windows])
 # archived capped, double uncapped and double capped centered variance; sums centered per channel
 den=np.zeros((3,3,2));floor=np.zeros((2,3,2))
 # capped retest vs archived, uncapped second vs capped first, uncapped proxy, proxy vs rounded uncapped
 se=np.zeros((4,2,len(t)))
 # collect gaps for exact sample medians, contiguous per scoring support
 gaps=np.empty((2,len(t[t>=5])*120,nc))
 off=np.cumsum([0]+[v-600 for v in lens]);decay=np.exp(-1/240)
 for c in range(nc):
  sums=np.zeros((3,3,2));ss=np.zeros_like(sums)
  for j,(a,b) in enumerate(bounds(lens)):
   sl=slice(a//120,b//120);row=x[c,a:b].astype('d')
   uc,g=trace(row,pp[0],not c and not j)
   cc,gc=trace(row,cap,not c and not j)
   gaps[:,off[j]:off[j+1],c]=[gc[600:],g[600:]]
   stored=y[c,:,a:b].astype('d');ccpaper=np.array(track(row,120,cap,True))
   assert np.array_equal(ccpaper.astype('f4'),stored)
   alt=np.array(track(row,120,ret,True));u2,_=trace(row,pp[1],False)
   lag=np.r_[0.,row[:-1]]
   power=lfilter([1-decay],[1,-decay],(row*row+lag*lag)/2)
   cross=lfilter([1-decay],[1,-decay],row*lag)
   proxy=np.stack([np.arccos(np.clip(cross/(power+1e-10),-1,1))*120/(2*np.pi),np.hypot(row,lag)])
   rounded=uc.astype('f4').astype('d')
   for k,e in enumerate((alt-stored,u2-stored,proxy-uc,proxy-rounded)):
    se[k,:,sl]+=[squares(v) for v in e]
   for w,part in enumerate([slice(0,600),slice(600,None),slice(600,None)]):
    if j==0 and w<2:continue
    for k,target in enumerate((stored,uc,ccpaper)):
     v=target[:,part];sums[k,w]+=v.sum(1);ss[k,w]+=np.einsum('ot,ot->o',v,v)
    for k,delta in enumerate((stored-ccpaper,uc-rounded)):
     e=delta[:,part];floor[k,w]+=np.einsum('ot,ot->o',e,e)
  den+=ss-sums**2/(N[None,:,None]/nc)
 np.testing.assert_allclose(den[0,1],d['matched'],rtol=1e-9)
 np.testing.assert_allclose(den[1,1],u['own_den'],rtol=1e-9)
 np.testing.assert_allclose(se[0,:,windows[1]].sum(0),data('Precision')['sse'][0,1],rtol=1e-9,atol=1e-25)
 assert np.isfinite(gaps).all() and (gaps>=0).all() and (gaps<=1).all()
 medgap=np.array([[np.median(part[off[1]:]),np.median(part)] for part in gaps])
 np.savez(out,se=se,den=den,floor=floor,N=N,medgap=medgap)
if __name__=='__main__':
 with ProcessPoolExecutor(12) as pool:list(pool.map(run,range(1,110)))
