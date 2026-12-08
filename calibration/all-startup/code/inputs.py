from pathlib import Path
import numpy as np,json,sys
from scipy.io import savemat,loadmat
sch=Path.cwd().parents[1]/'schalk'
sys.path.insert(0,str(sch/'code'))
from common import read_run
from features import preprocess
for i in range(1,110):
 if len(sys.argv)>1 and i not in set(map(int,sys.argv[1:])): continue
 id=f'S{i:03}';m=json.loads((sch/f'prepared/meta{i}.json').read_text())
 raw,labels,fs=read_run(i,3);p=np.array(m['params'])
 with np.load(sch/f'ica/{i:03}.npz') as q:
  assert list(q['lab'])==labels
  sel=m['selected']
  if sel:raw-=q['mix'][:,sel]@(q['unmix'][sel]@(raw-q['mu'][:,None]))
 rng=np.random.default_rng(20261207+i);starts=[]
 for level in [0,2,3,5,7]*3:
  ratio=10**(level+rng.uniform(-.25,.25));r=p[0]*10**rng.uniform(-1,1);pin=p[4]*10**rng.uniform(-1,1)
  starts.append(np.maximum([1e-7,1e-8,1e-7,1e-7,1e-5],[r,r*ratio,p[2]*rng.uniform(.8,1.2),p[3]*10**rng.uniform(-1,1),pin]))
 for index,key in enumerate(('first','second')):
  sample=raw[:,index*60*fs:(index+1)*60*fs]
  if sample.shape[1]!=60*fs:print('SHORT',id,key,sample.shape,fs,flush=True);continue
  y=preprocess(sample,fs).astype('d')*m['gain']
  old=Path('../octave-audit/inputs')/f'{id}.mat' if not index else Path('../equal-minute/inputs')/f'{id}_task.mat'
  if old.exists():
   x=loadmat(old);assert np.array_equal(x['ytr'],y) and np.array_equal(x['starts'],starts)
  if not index:assert np.isclose(np.mean(y**2),p[0],rtol=1e-12)
  savemat(f'inputs/{id}_{key}.mat',dict(ytr=y,starts=starts))
