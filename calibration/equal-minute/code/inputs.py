from pathlib import Path
import numpy as np,json,hashlib,urllib.request,sys
from scipy.io import savemat,loadmat
sch=Path.cwd().parents[1]/'schalk'
sys.path.insert(0,str(sch/'code'))
from common import read_run
from features import preprocess
checks={n.strip().lstrip('*'):h for h,n in (s.split(maxsplit=1) for s in (sch/'code/checksums.txt').read_text().splitlines())}
for file in sorted(Path('../octave-audit/inputs').glob('*.mat')):
 id=file.stem;orig=loadmat(file)
 if id.startswith('S'):
  i=int(id[1:]);m=json.loads((sch/f'prepared/meta{i}.json').read_text())
  for r,key,t in [(3,'task',60),(1,'rest',0)]:
   name=f'{id}/{id}R{r:02}.edf';path=sch/'edf'/name
   if not path.exists():
    data=urllib.request.urlopen('https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/'+name,timeout=60).read()
    assert hashlib.sha256(data).hexdigest()==checks[name];path.write_bytes(data)
   assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[name]
   raw,labels,fs=read_run(i,r)
   with np.load(sch/f'ica/{i:03}.npz') as q:
    assert list(q['lab'])==labels
    sel=m['selected']
    if sel:raw-=q['mix'][:,sel]@(q['unmix'][sel]@(raw-q['mu'][:,None]))
   raw=raw[:,t*fs:(t+60)*fs]
   if raw.shape[1]!=60*fs:
    print('SHORT',id,key,fs,raw.shape[1],flush=True);continue
   y=preprocess(raw,fs).astype('d')*m['gain'];assert y.shape==(64,7200)
   savemat(f'inputs/{id}_{key}.mat',dict(ytr=y,starts=orig['starts']))
 else:
  x=np.load(Path.cwd().parents[1]/f'emulation/data/x{int(id)-21000}.npy',mmap_mode='r')
  savemat(f'inputs/{id}_task.mat',dict(ytr=x[:,7200:14400].astype('d'),starts=orig['starts']))
