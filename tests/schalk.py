"""End-to-end CPU evaluation: first participant, all task runs, all six models."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'schalk/code'))
from download import get
from fit_ica import fit
from prepare_real import prepare
import test_models as inference
for subdir in ['ica','scores']:(root/'schalk'/subdir).mkdir(exist_ok=True)
for run in range(3,15):get((1,run))
fit(1)
prepare(1)
with (root/'results/schalk.csv').open() as f:
    reference={(r['model'],r['output']):float(r['nmse']) for r in csv.DictReader(f) if r['subject']=='1'}
for tag,names in [('linear',['Ridge','Forest']),('neural',['GP','CNN','TCN','LSTM'])]:
    inference.LOADED.clear()
    inference.evaluate(1,names)
    with np.load(root/f'schalk/scores/{tag}-1.npz') as data:
        for i,name in enumerate(names):
            actual=data['metrics'][i,:,:,0].sum(0)/data['var'].sum(0)
            expected=[reference[name,k] for k in ('Frequency','Amplitude')]
            print(name,'published',expected,'CPU',actual,flush=True)
            np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-10)
