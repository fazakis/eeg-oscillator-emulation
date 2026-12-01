"""Extract the full prespecified Schalk C3/R04 reference comparison."""
from pathlib import Path
import numpy as np
from scipy.io import savemat
import json
root = Path(__file__).resolve().parents[1]
data = root/'schalk/prepared'
meta = json.loads((data/'meta1.json').read_text())
c = meta['labels'].index('C3')
start, length = meta['lengths'][:2]
window = slice(start, start+length)
savemat(root/'generated/schalk-parity.mat',dict(
    x=np.load(data/'x1.npy',mmap_mode='r')[c,window],
    target=np.load(data/'y1.npy',mmap_mode='r')[c,:,window],
    pars=meta['params']))
