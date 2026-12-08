from pathlib import Path
import csv,json,sys
import numpy as np
from collections import defaultdict
root=Path.cwd().parents[1];base=root/'calibration/all-startup'
sys.path.insert(0,str(base/'code'))
from base import S,R,ids
names=['Fixed','Bounded retest','Uncapped retest']
def save(name,heads,rows):
 with open(name,'w') as f:w=csv.writer(f);w.writerow(heads);w.writerows(rows)
def first(p): return p[1]/p[0]
caps=[];events=[];late=[];direct=[];include_floor='--replay' in sys.argv
for id in ids:
 real=id.startswith('S');idx=int(id[1:]) if real else int(id)-21000
 p=json.loads((R/f'prepared/meta{idx}.json').read_text())['params'] if real else np.load(S/f'data/ref{idx}.npz')['params']
 load=lambda n:np.load(base/f'bins/{id}-{n}.npz')
 d=load('den')
 for k,t in enumerate([p,d['p2']]):
  ratio=first(t);caps.append([id,k+1,ratio,abs(ratio-1000)<=1e-9])
 if not real:continue
 lens=d['lens']//120
 errors=np.stack([load(n)['sse'][0] for n in ('Fixed','CappedRetest','UncappedRetest')])
 if include_floor:
  rep=np.load(f'rows/{id}.npz')['se']; errors[0]=rep[2]
 ss=0.;rr=0.
 for j,(a,b) in enumerate(zip(np.r_[0,np.cumsum(lens)[:-1]],np.cumsum(lens))):
  if not j:continue
  if include_floor:ss+=rep[3,a+5:b].sum();rr+=errors[2,a+5:b].sum()
  for k,name in enumerate(names):
   z=errors[k,a:b]/7680
   if len(z)>=60:
    rev=np.maximum.accumulate(np.sqrt(z[:60])[::-1])[::-1]
    for tol in [.1,.05,.02,.01,.005]:
     good=np.flatnonzero(rev<tol)
     events.append([id,j+3,name,tol,int(good[0]) if len(good) else 61])
   for t in (30,60):
    if len(z)<=t:continue
    rms=np.sqrt(z[t:].mean());floor=np.sqrt(rep[int(k==2),a+t:b].mean()/7680) if include_floor else np.nan
    late.append([id,j+3,name,t,rms,floor,rms<=np.sqrt(2)*floor])
 if include_floor:direct.append([id,ss/rr,ss/load('UncappedRetest')['own_den'][0],rr/load('UncappedRetest')['own_den'][0]])
save('cap-count.csv',['case','minute','ratio','at_cap'],caps)
for real in (True,False):
 for m in (1,2):
  rows=[r for r in caps if r[0].startswith('S')==real and r[1]==m];print(real,m,sum(r[-1] for r in rows),len(rows),min(r[2] for r in rows))
save('threshold-runs.csv',['case','run','method','tolerance_Hz','discard_s_61_is_not_reached'],events)
save('late-runs.csv',['case','run','method','from_s','RMSE_Hz','rounding_RMSE_Hz','at_floor'],late)
for name in names:
 for tol in [.1,.05,.02,.01,.005]:
  v=[r[-1] for r in events if r[2:4]==[name,tol]];print(name,tol,len(v),np.quantile(v,[.5,.9,.95],method='inverted_cdf'),v.count(61))
 for t in (30,60):
  rows=[r for r in late if r[2:4]==[name,t]];print(name,t,len(rows),np.quantile([r[4] for r in rows],[.5,.9]),sum(r[-1] for r in rows))
if direct:
 save('direct-uncapped.csv',['case','paired_ratio','fixed_NMSE','retest_NMSE'],direct)
 for subset in (direct,[r for r in direct if (int(r[0][1:])-1)%12]):
  z=np.array([r[1:] for r in subset]);print('direct',len(z),np.quantile(z[:,0],[.1,.25,.5,.75,.9]),np.median(z,axis=0),sum(z[:,0]<=1))
