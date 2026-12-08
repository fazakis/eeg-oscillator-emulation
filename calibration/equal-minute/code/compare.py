from pathlib import Path
import numpy as np,csv,itertools,json,sys
from scipy.io import loadmat,savemat
sys.path.insert(0,str(Path('../endpoint-stability/code').resolve()))
from score import trace,best
audit=Path('../octave-audit');prev=Path('../endpoint-stability');root=Path.cwd().parents[1];dest=Path('results')
windows=[0,2,5,10]
def endpoint(id,k=None):
    if k in ['task','rest']:files=[dest/f'fit_{id}_{k}_{s}.csv' for s in range(1,16)]
    elif k is not None:files=[prev/f'results/fit_{id}_{k}_{s}.csv' for s in range(1,16)]
    else:files=[audit/f'results/fit_{id}_{s}.csv' for s in range(1,16)]
    return np.stack([np.loadtxt(f,delimiter=',') for f in files])
def compare(id,retest):
    real=id.startswith('S'); vs=endpoint(id); win=best(vs); key=lambda v:f'fit{int(v[0]):02}'
    winner=key(win); params={winner:win[6:11].copy()}; pairs=[]; band={}
    def pair(name,a,b):pairs.append((name,a,b))
    if real:
        i=int(id[1:]);d=root/'schalk/prepared';m=json.loads((d/f'meta{i}.json').read_text());labels=m['labels'];gain=m['gain'];lengths=m['lengths'];offset=lengths[0] if retest else 0
        if retest:lengths=lengths[1:]
        segs=list(range(4 if retest else 3,15))
    else:
        i=int(id)-21000;d=root/'emulation/data';offset=14400 if retest else 0;lengths=[144000-offset];gain=1;segs=['min3-20' if retest else 'min1-20']
        labels='F5 F3 F1 Fz F2 F4 F6 FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6 P5 P3 P1 Pz P2 P4 P6 O1 Oz O2'.split()
    x=np.load(d/f'x{i}.npy',mmap_mode='r')
    assert x.shape==(len(labels),offset+sum(lengths))
    if retest:
        for period in (['task','rest'] if real else ['task']):
            if not Path(f'inputs/{id}_{period}.mat').exists():continue
            w=best(endpoint(id,period));params[period]=w[6:11].copy()
            pair(period,winner,period)
            test=np.ascontiguousarray(x[0,offset:offset+1200],dtype='d')
            savemat(f'checks/{id}_{period}.mat',dict(p=params[period],J=w[12],test=test,expected=trace(test,params[period])))
    else:
        params['cap']=loadmat(audit/f'inputs/{id}.mat')['bounded'].ravel()
        pair('cap','cap',winner)
        for k in (1,2):params[f'half{k}']=best(endpoint(id,k))[6:11].copy()
        pair('halves','half1','half2')
        if real:
            for q in (10000,100000,1000000):
                name=f'q{q}';p=params['cap'].copy();p[1]=p[0]*q;params[name]=p;pair(name,'cap',name)
        tight=set()
        for v in vs:
            if v[12]<=win[12]*(1+0.001):params[key(v)]=v[6:11].copy()
            if v[12]<=win[12]*(1+0.0001):tight.add(key(v))
        for a,b in itertools.combinations(sorted(k for k in params if k.startswith('fit')),2):
            pair('near',a,b);band[(a,b)]=a in tight and b in tight
    keys=list(params);ix={k:j for j,k in enumerate(keys)};nch=len(labels);nseg=len(segs)
    E=np.zeros((len(pairs),4,2));peaks=np.full((len(pairs),2),-1.);loc=np.zeros((len(pairs),2,3),int)
    denom=np.zeros((len(params),4,2))
    for c in range(nch):
        start=offset
        moments=np.zeros_like(denom);mu=np.zeros_like(denom);n=np.zeros(4)
        for run,L in enumerate(lengths):
            row=np.ascontiguousarray(x[c,start:start+L],dtype='d');start+=L
            z={k:trace(row,p) for k,p in params.items()};borders=[0,240,600,1200,L]
            nn=L-120*np.array(windows);old=n.copy();n+=nn
            for k,raw in z.items():
                assert np.isfinite(raw).all(),(id,k)
                j=ix[k]
                # Stable centered sums within each run; merge within electrode, never across electrodes.
                for t in range(4):
                    v=raw[:,borders[t]:];vmean=v.mean(axis=1);vc=v-vmean[:,None];delta=vmean-mu[j,t]
                    moments[j,t]+=np.einsum('ij,ij->i',vc,vc)+delta**2*old[t]*nn[t]/n[t]
                    mu[j,t]+=delta*nn[t]/n[t]
            for j,(_,a,b) in enumerate(pairs):
                v=z[a]-z[b]
                for t in range(4):
                    binv=v[:,borders[t]:borders[t+1]]
                    E[j,t]+=np.einsum('ij,ij->i',binv,binv)
                av=abs(v);idx=np.argmax(av,axis=1);mval=av[np.arange(2),idx]
                for o in np.flatnonzero(mval>peaks[j]):
                    peaks[j,o]=mval[o];loc[j,o]=[run,c,idx[o]]
        denom+=moments
    header='case comparison reference alternative near_band_pct output trim_s nmse rmse startup_sse_fraction peak_abs peak_segment peak_channel peak_time_s channel_samples denominator sse'.split()
    with open(dest/f'metrics_{id}_{"new" if retest else "prior"}.csv','w') as f:
        w=csv.writer(f);w.writerow(header)
        for j,(name,a,b) in enumerate(pairs):
            groups=([.01,.1] if band.get((a,b)) else [.1]) if name=='near' else ['']
            for lo,hi in ([(a,b),(b,a)] if name=='near' else [(a,b)]):
                for o,out in enumerate(['frequency','amplitude']):
                    unit=gain if o else 1;run,ch,sample=loc[j,o]
                    total=E[j,:,o].sum()
                    for t,sec in enumerate(windows):
                        n=nch*(sum(lengths)-120*sec*nseg);sse=E[j,t:,o].sum();ss=denom[ix[lo],t,o]
                        for g in groups:w.writerow([id,name,lo,hi,g,out,sec,sse/ss,np.sqrt(sse/n)/unit,E[j,:t,o].sum()/total if total else np.nan,peaks[j,o]/unit,segs[run],labels[ch],sample/120,n,ss,sse])
if __name__=='__main__':compare(sys.argv[1],sys.argv[2]=='new')
