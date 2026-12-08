from pathlib import Path
import numpy as np,json
ROOT=Path.cwd().parents[1]; S=ROOT/'emulation';R=ROOT/'schalk'
def paths(id):
 real=id.startswith('S');idx=int(id[1:]) if real else int(id)-21000
 root=R/'prepared' if real else S/'data'
 x=np.load(root/f'x{idx}.npy',mmap_mode='r')
 y=np.load(root/f'y{idx}.npy',mmap_mode='r')
 meta=json.loads((root/f'meta{idx}.json').read_text()) if real else {}
 lens=meta.get('lengths',[144000]);assert sum(lens)==x.shape[1] and all(n%120==0 for n in lens)
 return idx,x,y,meta,lens
ids=[f'S{i:03}' for i in range(1,110)]+[str(21000+i) for i in range(100)]
def squares(e):
 return np.einsum('csb,csb->s',e.reshape(-1,e.shape[-1]//120,120),e.reshape(-1,e.shape[-1]//120,120))
def errbin(pred,ref):
 return np.stack([squares(pred[:,o,:].astype('d')-ref[:,o,:]) for o in range(2)])
def bounds(lens):
 start=0
 for n in lens:
  yield start,start+n
  start+=n
def save(id,name,**data):
 f=Path(f'bins/{id}-{name}.npz');tmp=f.with_suffix('.tmp.npz');np.savez(tmp,**data);tmp.replace(f)
