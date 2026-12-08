"""Validate the entire first-minute profile, multistart winners, and S001 held-out replay."""
from pathlib import Path
import csv
import ctypes
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CAL=ROOT/'calibration'
DATA=CAL/'results'
def rows(path):
    with (DATA/path).open() as f:
        return list(csv.DictReader(f))

grid=rows('octave-audit/grid.csv')
fits=rows('octave-audit/uncapped-fits.csv')
for case in ['21000','S001']:
    prefix=CAL/'octave-audit/results'
    stored=[r for r in grid if r['Case']==case]
    actual=np.loadtxt(prefix/f'grid_{case}.csv',delimiter=',')
    expected=[[float(r[k]) for k in ['R multiplier','log10 ratio','objective','nonfinite channels']] for r in stored]
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-9)
    starts=[r for r in fits if r['Case']==case]
    for r in starts:
        endpoint=np.loadtxt(prefix/f"fit_{case}_{int(float(r['start']))}.csv",delimiter=',')
        np.testing.assert_allclose(endpoint[12],float(r['objective']),rtol=0,atol=1e-9)
    winner=min(starts,key=lambda r:float(r['objective']))
    checked=np.loadtxt(prefix/f'best_literal_{case}.csv',delimiter=',')
    assert checked[0]==float(winner['start']) and checked[-1]==0
    np.testing.assert_allclose(checked[6],float(winner['end_ratio']),rtol=1e-10)
    np.testing.assert_allclose(checked[-2],float(winner['objective']),rtol=0,atol=1e-9)
    print(case,'start',int(checked[0]),'Q/R',checked[6],'literal cost',checked[-2])
winners=rows('matched-reuse/winners.csv')
q,p,f,d=np.median([[float(r[k]) for k in ['Q_over_R','P_over_R','frequency_Hz','damping']] for r in winners],axis=0)
reuse=np.array([1,q,2*np.pi*f,d,p])
reference=next(r for r in rows('all-startup/results/uncapped-winners.csv') if (r['case'],r['period'])==('S001','first'))
ref=np.array([float(reference[k]) for k in ['R','Q','omega','alpha','P0']])
ptr=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS')
fun=ctypes.CDLL(str(CAL/'endpoint-stability/code/trace.so')).trace
fun.argtypes=[ptr,ptr,ctypes.c_int,ptr,ptr]
fun.restype=None
def trace(row,par):
    z=np.empty((2,len(row)))
    fun(par,row,len(row),*z)
    return z
prep=ROOT/'schalk/prepared'
x=np.load(prep/'x1.npy',mmap_mode='r')
meta=json.loads((prep/'meta1.json').read_text())
edges=np.r_[0,np.cumsum(meta['lengths'])]
sse=np.zeros(2)
den=np.zeros(2)
for channel in x:
    targets=[]
    for a,b in zip(edges[1:-1],edges[2:]):
        row=np.ascontiguousarray(channel[a:b],dtype='d')
        z=trace(row,ref)[:,600:]
        targets.append(z)
        sse+=np.square(trace(row,reuse)[:,600:]-z).sum(1)
    joined=np.concatenate(targets,axis=1)
    den+=np.square(joined-joined.mean(1)[:,None]).sum(1)
recorded={r['output']:float(r['NMSE']) for r in rows('matched-reuse/matched-scores.csv') if r['case']=='S001'}
np.testing.assert_allclose(sse/den,[recorded['frequency'],recorded['amplitude']],rtol=1e-8,atol=0)
print('S001 post-5-s NMSE, frequency and amplitude:',sse/den)
