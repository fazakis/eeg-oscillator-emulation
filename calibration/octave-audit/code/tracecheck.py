from pathlib import Path
import numpy as np,json,sys
from scipy.io import savemat
root=Path.cwd().parents[1]/'schalk/prepared'
sys.path.insert(0,str(Path.cwd().parents[1]/'simulation'))
from simulation import track
m=json.loads((root/'meta97.json').read_text())
x=np.load(root/'x97.npy',mmap_mode='r')[m['labels'].index('C3'),:m['lengths'][0]].astype('d')
p=np.array(m['params']); checks=[]
for ratio in (1e3,1e4,1e5,1e6):
    p[1]=p[0]*ratio
    checks.append(track(x,120,p,True))
savemat('validation/tracecheck.mat',dict(x=x,p=p,gain=m['gain'],ref=np.array(checks)))
