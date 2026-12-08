"""One fixed setting from 100 synthetic winners. No Schalk data enter its construction."""
from pathlib import Path
import numpy as np,csv,sys,ctypes as ct,json
from concurrent.futures import ProcessPoolExecutor
root=Path.cwd().parents[1]
base=root/'calibration/all-startup'
prev=root/'calibration/absolute'
sys.path.insert(0,str(base/'code'))
from base import paths,bounds
ptr=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS')
fun=ct.CDLL(str(base/'code/trace.so')).trace;fun.argtypes=[ptr,ptr,ct.c_int,ptr,ptr];fun.restype=None
def trace(row,p):
 z=np.empty((2,len(row)));fun(p,row,len(row),*z);return z
def write(name,heads,rows):
 with open(name,'w') as f:w=csv.writer(f);w.writerow(heads);w.writerows(rows)
def make_reuse():
 winners=[];out=[]
 for id in range(21000,21100):
  a=np.stack([np.loadtxt(f'fits/fit_{id}_{k}.csv',delimiter=',') for k in range(1,16)])
  assert np.array_equal(a[:,0],np.arange(1,16))
  idx=np.argmin(np.where(np.isfinite(a[:,12]),a[:,12],np.inf))
  k,R,Q,omega,alpha,P,Jliteral,J=np.loadtxt(f'checks/{id}.csv',delimiter=',')
  assert idx+1==k and np.allclose([R,Q,omega,alpha,P],a[idx,6:11],rtol=1e-14) and abs(Jliteral-J)<1e-9 and J==a[idx,12]
  winners.append([id,k,J,Jliteral,Q/R,P/R,omega/(2*np.pi),alpha])
  out.extend([[id,*v] for v in a])
 write('all-endpoints.csv',['seed','start','R_start','Q_start','omega_start','alpha_start','P_start','R','Q','omega','alpha','P','ratio','cost','status','iterations','nf','evals','nonfinite_calls'],out)
 write('winners.csv',['seed','start','cost','literal_cost','Q_over_R','P_over_R','frequency_Hz','damping'],winners)
 ratio,pr,f0,alpha=np.median(np.array(winners)[:,4:],axis=0)
 return np.array([1.,ratio,2*np.pi*f0,alpha,pr])
def work(i):
 id=f'S{i:03}';_,x,_,m,lens=paths(id)
 pars=np.load(base/f'bins/{id}-UncappedRetest.npz')['wins'][:,6:11].copy()
 p=np.load('parameters.npy')
 sse=np.zeros((2,sum(lens)//120));den=np.zeros(2);floor=np.zeros(2); ret=np.zeros(2)
 for c in range(len(x)):
  channel=[]
  for j,(a,b) in enumerate(bounds(lens)):
   if j==0:continue
   row=np.ascontiguousarray(x[c,a:b],dtype='d');z=trace(row,pars[0]);f=trace(row,p)
   diff=f-z
   sse[:,a//120:b//120]+=(diff*diff).reshape(2,-1,120).sum(2)
   zz=z[:,600:];floor+=((zz-zz.astype('f4'))**2).sum(1);channel.append(zz)
   if c==0 and j==1:
    np.testing.assert_allclose(f,trace(row,p*np.array([3,3,1,1,3])),rtol=1e-8,atol=1e-8)
  v=np.concatenate(channel,axis=1);den+=((v-v.mean(1)[:,None])**2).sum(1)
 d=np.load(base/f'bins/{id}-UncappedRetest.npz');np.testing.assert_allclose(den,d['own_den'],rtol=1e-9)
 np.savez(f'rows/{id}.npz',sse=sse,den=den,floor=floor)
def summarize():
 tol=[.1,.05,.02,.01,.005];events=[];late=[];scores=[]
 for i in range(1,110):
  id=f'S{i:03}';m=json.loads((Path.cwd().parents[1]/f'schalk/prepared/meta{i}.json').read_text())
  length=np.array(m['lengths'])//120;row=np.load(f'rows/{id}.npz'); sse=row['sse'];den=row['den'];floor=row['floor']
  prior=np.load(prev/f'rows/{id}.npz')['se']; ret=np.load(base/f'bins/{id}-UncappedRetest.npz')['sse']
  mask=np.zeros(sum(length),dtype=bool)
  for j,(a,b) in enumerate(bounds(length)):
   if not j:continue
   mask[a+5:b]=True;z=sse[0,a:b]/7680
   if len(z)>=60:
    reverse=np.maximum.accumulate(np.sqrt(z[:60])[::-1])[::-1]
    for t in tol:
     ok=np.flatnonzero(reverse<t);events.append([id,j+3,t,int(ok[0]) if ok.size else 61])
   for name,ss in [('Matched',sse[0]),('Mixed',prior[3])]:
    for t in [30,60]:
     if b-a<=t:continue
     err=ss[a+t:b].mean()/7680;rounding=prior[1,a+t:b].mean()/7680
     late.append([id,j+3,name,t,np.sqrt(err),np.sqrt(rounding),int(err<=2*rounding)])
  for k,o in enumerate(['frequency','amplitude']):
   e=sse[k,mask].sum();r=ret[k,mask].sum();N=mask.sum()*7680
   scores.append([id,o,e/den[k],r/den[k],np.sqrt(e/N)/(m['gain'] if k else 1),np.sqrt(r/N)/(m['gain'] if k else 1),floor[k]/den[k],e<=2*floor[k],r<=2*floor[k],e/r if min(r,e)>2*floor[k] else None,e<=r])
 write('matched-scores.csv',['case','output','NMSE','retest_NMSE','RMSE','retest_RMSE','floor_NMSE','at_floor','retest_floor','ratio','within'],scores)
 write('threshold-runs.csv',['case','run','tolerance','start_or_61'],events);write('late-runs.csv',['case','run','method','from_s','RMSE','floor_RMSE','at_floor'],late)
 res={'tolerance':{},'late':{},'scores':{}}
 for t in tol:
  v=[r[-1] for r in events if r[2]==t];assert len(v)==1198
  res['tolerance'][t]=[*map(int,np.quantile(v,[.5,.9,.95],method='inverted_cdf')),v.count(61)]
 for name in ['Matched','Mixed']:
  for t in [30,60]:
   a=[r for r in late if r[2:4]==[name,t]];assert len(a)==1199-(t==60)
   res['late'][name+str(t)]=[*np.quantile([r[4] for r in a],[.5,.9]),sum(r[-1] for r in a)]
 for n in [99,109]:
  for o in ['frequency','amplitude']:
   a=[r for r in scores if r[1]==o and (n==109 or (int(r[0][1:])-1)%12)];assert len(a)==n
   ratios=[r[-2] for r in a if r[-2] is not None];q=np.quantile(ratios,[.1,.25,.5,.75,.9]).tolist() if len(ratios)==n else None
   res['scores'][o+str(n)]=dict(medians=np.median(np.array([r[2:7] for r in a]),axis=0).tolist(),ratio=q,within=int(sum(r[-1] for r in a)),floor=int(sum(r[7] for r in a)),retest_floor=int(sum(r[8] for r in a)))
 Path('summary.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
 np.save('parameters.npy',make_reuse())
 with ProcessPoolExecutor(12) as pool:list(pool.map(work,range(1,110)))
 summarize()
