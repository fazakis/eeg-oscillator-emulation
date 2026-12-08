"""Run study stages locally from the recordings prepared by scripts/reproduce.sh."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

CAL = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage', choices=['profiles','halves','retests','cohort','absolute','matched','all'])
parser.add_argument('--jobs',type=int,default=4,help='parallel Octave starts')
parser.add_argument('--octave',default='octave-cli')
args=parser.parse_args()
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')

def enter(stage,*folders):
    os.chdir(CAL/stage)
    for folder in folders:
        Path(folder).mkdir(exist_ok=True)

def py(file,*arguments):
    subprocess.run([sys.executable,file,*arguments],check=True,env=env)

def octave(file,**kwargs):
    subprocess.run([args.octave,'-qf','code/'+file],env={**env,**kwargs},check=True)

def starts(file,case,first=1,**kwargs):
    def fit(k):
        octave(file,CASEID=case,STARTID=str(k),**kwargs)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(fit,range(first,16)))

def cases(path='inputs'):
    return sorted(p.stem for p in Path(path).glob('*.mat'))

def profiles():
    enter('octave-audit','results','inputs','validation')
    py('code/inputs.py')
    for case in cases():
        starts('worker.m',case,0)
        octave('check.m',CASEID=case)
        octave('verify_best.m',CASEID=case)
    py('code/traces.py')
    py('code/tracecheck.py')
    octave('tracecheck.m')
    py('code/report.py')

def halves():
    enter('endpoint-stability','results','checks')
    for case in cases('../octave-audit/inputs'):
        for half in ['1','2']:
            starts('half.m',case,HALF=half)
        for kind in ['minute','half']:
            py('code/score.py',case,kind)
            octave('verify.m',CASEID=case,KIND=kind)
    py('code/summarize.py')

def retests():
    enter('equal-minute','inputs','results','checks')
    py('code/inputs.py')
    for case in cases():
        starts('fit.m',case)
    for case in cases('../octave-audit/inputs'):
        for kind in ['new','prior']:
            py('code/compare.py',case,kind)
    for case in cases():
        octave('check.m',TARGET=case)
    py('code/report.py')

def cohort():
    enter('all-startup','inputs','fits','bins','checks','results')
    py('code/inputs.py')
    for case in cases():
        starts('fit.m',case)
    for i in range(1,110):
        case=f'S{i:03}'
        py('code/uncap_score.py',case)
        for minute in ['first','second']:
            octave('literal.m',TARGET=case+'_'+minute)
    py('code/basic.py')
    for backend in ['real','synth','classical']:
        py('code/ml.py',backend)
    for file in ['precision','report','prec_report','unc_time','common_precision']:
        py(f'code/{file}.py')
    enter('retest-proxies','rows')
    py('run.py')
    py('report.py')
    enter('restart-summary','rows')
    py('second.py')
    py('report.py')

def absolute():
    enter('absolute','rows')
    py('ab.py')
    py('replay.py')
    py('absolute.py','--replay')
    py('windows.py')

def matched():
    enter('matched-reuse','rows','inputs','fits','checks')
    py('code/inputs.py')
    for case in cases():
        starts('fit.m',case)
        octave('check.m',CASEID=case)
    py('code/score.py')

stages=[profiles,halves,retests,cohort,absolute,matched]
for stage in stages:
    if args.stage in ('all',stage.__name__):
        stage()
