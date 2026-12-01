from concurrent.futures import ProcessPoolExecutor
import time
from common import *
from scipy import signal
from picard import picard
def fit(s):
    out=ROOT/f'ica/{s:03d}.npz'
    if out.exists():return
    while not (ROOT/f'edf/S{s:03d}/S{s:03d}R03.edf').exists():time.sleep(1)
    x,lab,fs=read_run(s,3,60)
    x=signal.sosfiltfilt(signal.butter(4,[1,40],btype='bandpass',fs=fs,output='sos'),x)
    k,w,y,mu,it=picard(x,n_components=32,random_state=1000+s,tol=1e-5,max_iter=300,return_X_mean=True,return_n_iter=True)
    unmix=w@k; mix=np.linalg.pinv(unmix)
    def avg(region):
        return x[[lab.index(v) for v in region]].mean(0)
    front=['FP1','FPZ','FP2','AF7','AF3','AFZ','AF4','AF8','F7','F8']
    back=['C3','CZ','C4','P3','PZ','P4','O1','OZ','O2']
    v=avg(['FP1','FP2'])-avg(['C3','CZ','C4'])
    h=avg(['AF7','F7'])-avg(['AF8','F8'])
    corr=np.abs(np.corrcoef(np.vstack([y,v,h]))[:32,-2:])
    ratio=np.sqrt(np.mean(mix[[lab.index(i) for i in front]]**2,axis=0)/(np.mean(mix[[lab.index(i) for i in back]]**2,axis=0)+1e-16))
    freq,power=signal.welch(y,fs,nperseg=fs*2)
    low=power[:,(freq>=1)&(freq<=5)].sum(1)/power[:,(freq>=1)&(freq<=35)].sum(1)
    frontal_peak=np.array([lab[i] in front for i in np.argmax(abs(mix),axis=0)])
    cand=np.flatnonzero((corr.max(1)>=.35)&(ratio>=1.8)&(low>=.47)&frontal_peak)
    np.savez(out,unmix=unmix,mix=mix,mu=mu.ravel(),lab=lab,fs=fs,source=y[cand].astype('f4'),cand=cand,corr=corr,ratio=ratio,low=low,iterations=it)
    print(s,cand.tolist(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(9) as p:list(p.map(fit,range(1,110)))
