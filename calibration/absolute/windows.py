"""R04–R14 per-participant window scores, using the target variance on each window."""
from pathlib import Path
import csv
import numpy as np
base=Path('../all-startup/bins')
with open('window-check.csv','w') as stream:
    writer=csv.writer(stream)
    writer.writerow(['participant','method','period','frequency','amplitude'])
    for i in range(1,110):
        case=f'S{i:03}'
        d=np.load(base/f'{case}-den.npz')
        lengths=d['lens']//120
        seconds=np.concatenate([np.arange(length) for length in lengths])
        task=np.repeat(np.arange(len(lengths)),lengths)>0
        early=np.load(f'../retest-proxies/rows/{case}.npz')['den'][0,0]
        for model in ['Fixed','Ridge','Forest','GP','TCN','LSTM','CNN','Proxy']:
            sse=np.load(base/f'{case}-{model}.npz')['sse']
            for name,keep,den in [('full',task,d['matched0']),('first5',task&(seconds<5),early),('post5',task&(seconds>=5),d['matched'])]:
                writer.writerow([case,model,name,*np.divide(sse[:,keep].sum(1),den)])

# Export the waveform excerpt from the same first-minute uncapped replay.
import sys
import json
sys.path.insert(0,str(Path('../endpoint-stability/code').resolve()))
from score import trace
prepared=Path('../../schalk/prepared')
meta=json.loads((prepared/'meta1.json').read_text())
a,b=np.cumsum(meta['lengths'])[:2]
row=np.ascontiguousarray(np.load(prepared/'x1.npy',mmap_mode='r')[meta['labels'].index('C3'),a:b],dtype='d')
params=np.load(base/'S001-UncappedRetest.npz')['wins'][0,6:11].copy()
amp=trace(row,params)[1]
norm=np.hypot(row,np.r_[0.,row[:-1]])
indices=np.arange(7200,7320)
gain=meta['gain']
np.savetxt('figure4-trace.csv',np.c_[indices/120,row[indices]/gain,amp[indices]/gain,norm[indices]/gain],delimiter=',',header='seconds,EEG_uV,uncapped_amplitude_uV,two_sample_norm_uV',comments='')
