"""Time fifteen starts, including Octave process launch and result writing."""
import csv
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
parser=ArgumentParser(description=__doc__)
parser.add_argument('mode',choices=['serial','parallel'])
parser.add_argument('--octave',default='octave-cli')
args=parser.parse_args()
out=Path(__file__).resolve().parent
os.chdir(out.parent/'all-startup')
def measure(job):
    case,cpu=job
    def start(k):
        affinity=str(cpu) if args.mode=='serial' else '0-15'
        subprocess.run(['taskset','-c',affinity,args.octave,'-qf','code/fit.m'],check=True,env=dict(os.environ,CASEID=case,STARTID=str(k),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    tic=time.perf_counter()
    with ThreadPoolExecutor(1 if args.mode=='serial' else 15) as pool:
        list(pool.map(start,range(1,16)))
    return case,time.perf_counter()-tic
jobs=[(f'S{i:03}_first',core) for i,core in zip([1,28,55,82,109],[0,2,4,6,8])]
with ThreadPoolExecutor(5 if args.mode=='serial' else 1) as pool:
    rows=list(pool.map(measure,jobs))
with (out/(args.mode+'.csv')).open('w') as stream:
    writer=csv.writer(stream)
    writer.writerow(['case','seconds'])
    writer.writerows(rows)
