from pathlib import Path
import sys
import numpy as np
WORK=Path(__file__).resolve().parent
ROOT=WORK.parent
REPO=ROOT.parent
MODELS=REPO/'emulation/code'
sys.path[:0]=[str(MODELS),str(REPO/'simulation')]
import pyedflib
def read_run(subject,run,seconds=None):
    path=ROOT/f'edf/S{subject:03d}/S{subject:03d}R{run:02d}.edf'
    with pyedflib.EdfReader(str(path)) as f:
        labels=[n.strip('. ').upper() for n in f.getSignalLabels()]
        rates=np.asarray(f.getSampleFrequencies())
        assert len(labels)==len(set(labels))==64 and len(set(rates))==1
        fs=int(rates[0]); assert fs==rates[0]
        assert all(f.getPhysicalDimension(i).strip() in ('uV','µV') for i in range(64))
        count=int(f.getNSamples()[0])
        if seconds is not None: count=min(count,seconds*fs)
        return np.stack([f.readSignal(i,0,count) for i in range(64)]),labels,fs
