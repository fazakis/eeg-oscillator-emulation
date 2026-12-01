from concurrent.futures import ProcessPoolExecutor
from functools import partial
import argparse
from score import WORK,score
import numpy as np

def run(d,name):
    score(d,name,np.load(WORK.parent/f'pred/{name}-{d}.npy',mmap_mode='r'))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('model',nargs='?',default='TCN',choices=['TCN','LSTM','CNN'])
    name=args.parse_args().model
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(partial(run,name=name),range(100)))
