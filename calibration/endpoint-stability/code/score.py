from pathlib import Path
import csv, ctypes as ct, itertools,json,sys
import numpy as np
from scipy.io import savemat,loadmat
prior=Path('../octave-audit'); dest=Path('results')
pointer=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
fun=ct.CDLL(str((Path(__file__).resolve().parent/'trace.so'))).trace
fun.argtypes=[pointer,pointer,ct.c_int,pointer,pointer];fun.restype=None
def trace(row,p):
    z=np.empty((2,len(row)));fun(p,row,len(row),z[0],z[1]);return z
def fits(id,half):
    return np.stack([np.loadtxt((dest if half else prior/'results')/(f'fit_{id}_'+(f'{half}_' if half else '')+f'{k}.csv'),delimiter=',') for k in range(1,16)])
def best(a):
    return a[np.nanargmin(a[:,12])]
def score(id,kind):
    inp=loadmat(prior/f'inputs/{id}.mat')
    if id[0]=='S':
        idx=int(id[1:]);d=Path.cwd().parents[1]/'schalk/prepared'
        m=json.loads((d/f'meta{idx}.json').read_text()); lengths=m['lengths'];gain=m['gain']
    else:
        idx=int(id)-21000;d=Path.cwd().parents[1]/'emulation/data'; lengths=[144000];gain=1.
    x=np.load(d/f'x{idx}.npy',mmap_mode='r')
    stored=np.load(d/f'y{idx}.npy',mmap_mode='r')
    assert x.shape==(64 if id[0]=='S' else 38,sum(lengths))
    if kind=='minute':
        fs=fits(id,0); b=best(fs)
        eligible=fs[fs[:,12]<=b[12]*(1+0.001)]
        params={int(row[0]):row[6:11].copy() for row in eligible};params[0]=inp['bounded'].ravel()
        pairs=[(0,int(b[0])),*itertools.combinations(sorted(set(params)-{0}),2)]
    else:
        params={h:best(fits(id,h))[6:11].copy() for h in (1,2)}
        pairs=[(1,2)]
    n=0;ss=np.zeros((len(pairs),2));peak=ss.copy()
    caperr=np.zeros(2);capmax=np.zeros(2);start=0
    savemat(f'checks/{kind}_{id}.mat',dict(params=np.array(list(params.values())),keys=list(params),x=x[0,:1200].astype('d'),expected=np.array([trace(np.ascontiguousarray(x[0,:1200],dtype='d'),p) for p in params.values()])))
    for length in lengths:
        end=start+length
        for c in range(x.shape[0]):
            row=np.ascontiguousarray(x[c,start:end],dtype='d')
            z={k:trace(row,p) for k,p in params.items()}
            for k,out in z.items():
                if not np.isfinite(out).all():raise ValueError((id,kind,k,c,start,'nonfinite'))
            if kind=='minute':
                target=stored[c,:,start:end].astype('d')
                caperr=np.maximum(caperr,np.max(abs(z[0]-target),axis=1))
                capmax=np.maximum(capmax,np.max(abs(target),axis=1))
            for j,(k,l) in enumerate(pairs):
                df=z[k]-z[l]
                ss[j]+=np.einsum('ij,ij->i',df,df)
                peak[j]=np.maximum(peak[j],np.max(abs(df),axis=1))
            n+=length
        start=end
    assert n==x.size
    assert np.all(caperr<=2e-6*(1+capmax)),(id,caperr,capmax)
    rmse=np.sqrt(ss/n);rmse[:,1]/=gain;peak[:,1]/=gain
    with open(dest/f'pairs_{kind}_{id}.csv','w') as f:
        w=csv.writer(f);w.writerow(['left','right','n_channel_samples','rmse_Hz','rmse_amp','max_Hz','max_amp'])
        w.writerows([[*pair,n,*rmse[i],*peak[i]] for i,pair in enumerate(pairs)])
    if kind=='minute':np.savetxt(f'checks/capped_{id}.csv',np.stack([caperr,capmax]),delimiter=',')
if __name__=='__main__':score(*sys.argv[1:])
