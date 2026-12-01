"""End-to-end CPU evaluation: first participant, all task runs, all six models."""
import os
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cuda',action='store_true',help='Use the reference GPU backend for neural models and the GP')
args=parser.parse_args()
if not args.cuda:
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
if args.cuda and inference.DEVICE!='cuda':
    raise RuntimeError('This check needs a CUDA build of PyTorch and a CUDA device')
inference.SCORE=root/'generated'/('check-cuda' if args.cuda else 'check-cpu')
inference.SCORE.mkdir(parents=True,exist_ok=True)
for subdir in ['ica','scores']:(root/'schalk'/subdir).mkdir(exist_ok=True)
for run in range(3,15):get((1,run))
fit(1)
prepare(1)
with (root/'results/schalk.csv').open() as f:
    reference={(r['model'],r['output']):float(r['nmse']) for r in csv.DictReader(f) if r['subject']=='1'}
for tag,names in [('linear',['Ridge','Forest']),('neural',['GP','CNN','TCN','LSTM'])]:
    inference.LOADED.clear()
    inference.evaluate(1,names)
    with np.load(inference.SCORE/f'{tag}-1.npz') as data:
        for i,name in enumerate(names):
            actual=data['metrics'][i,:,:,0].sum(0)/data['var'].sum(0)
            expected=[reference[name,k] for k in ('Frequency','Amplitude')]
            print(name,'published',expected,inference.DEVICE,actual,flush=True)
            np.testing.assert_allclose(actual,expected,rtol=(1e-10 if args.cuda or tag=='linear' else 2e-4),atol=1e-10)
