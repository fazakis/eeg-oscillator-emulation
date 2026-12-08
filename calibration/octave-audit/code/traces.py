from pathlib import Path
import sys,json,csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
root=Path.cwd().parents[1]/'schalk/prepared'
sys.path.insert(0,str(Path.cwd().parents[1]/'simulation'))
from simulation import track
def run(s):
    m=json.loads((root/f'meta{s}.json').read_text()); x=np.load(root/f'x{s}.npy',mmap_mode='r')
    stored=np.load(root/f'y{s}.npy',mmap_mode='r')
    pars=np.array(m['params']); acc=np.zeros((3,2)); peak=acc.copy()
    start=0
    for length in m['lengths']:
        end=start+length
        for c,row in enumerate(x[:,start:end]):
            ref=np.array(track(row,120,pars,True))
            assert np.array_equal(ref.astype('f4'),stored[c,:,start:end])
            for j,q in enumerate([1e4,1e5,1e6]):
                p=pars.copy();p[1]=p[0]*q
                diff=np.array(track(row,120,p,True))-ref
                diff[1]/=m['gain']
                acc[j]+=np.sum(diff**2,axis=1)
                peak[j]=np.maximum(peak[j],np.max(abs(diff),axis=1))
        start=end
    assert start==x.shape[1]
    rmse=np.sqrt(acc/x.size)
    return [[s,q,x.size,*rmse[j],*peak[j]] for j,q in enumerate([1e4,1e5,1e6])]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool,open('results/traces.csv','w') as f:
        w=csv.writer(f);w.writerow(['participant','ratio','channel_samples','rmse_Hz','rmse_uV','max_Hz','max_uV'])
        for rows in pool.map(run,range(1,110,12)):w.writerows(rows);f.flush()
