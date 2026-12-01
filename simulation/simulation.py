"""Seeded reconstruction, not the authors' missing simulation generator."""
from pathlib import Path
import ctypes as ct
import math
import numpy as np
from scipy import signal, optimize, stats

OUT=Path(__file__).resolve().parent.parent
CACHE=OUT/'generated'/'simulation'
CHANNELS='F5 F3 F1 Fz F2 F4 F6 FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6 P5 P3 P1 Pz P2 P4 P6 O1 Oz O2'.split()
FS=500; SEC=1200; N=FS*SEC
D=ct.POINTER(ct.c_double)
fn=ct.CDLL(str(CACHE/'tracker.so')).track
fn.argtypes=[D,ct.c_int,ct.c_double,D,ct.c_int,D,D]; fn.restype=ct.c_double
def ptr(a): return a.ctypes.data_as(D)
def track(y,fs,pars,output=False):
    y=np.ascontiguousarray(y,dtype='d'); pars=np.ascontiguousarray(pars,dtype='d')
    f=np.empty_like(y) if output else None
    a=np.empty_like(y) if output else None
    cost=fn(ptr(y),len(y),fs,ptr(pars),fs,ptr(f) if output else None,ptr(a) if output else None)
    if output and not np.isfinite(cost): raise FloatingPointError('unstable EKF')
    return (f,a) if output else cost

def resonator(f,r,drive):
    # Time-varying coefficients; use C compiled recurrence, never blockwise filters.
    f=np.ascontiguousarray(2*r*np.cos(2*np.pi*f/FS))
    b=np.ascontiguousarray(-r*r); drive=np.ascontiguousarray(drive)
    result=np.empty_like(drive)
    recur(ptr(f),ptr(b),ptr(drive),len(drive),ptr(result))
    return result
recur=ct.CDLL(str(CACHE/'tracker.so')).resonate
recur.argtypes=[D,D,D,ct.c_int,D]; recur.restype=None

def generate(dataset):
    rng=np.random.default_rng(21000+dataset)
    path=CACHE/f'eeg-{dataset}.npy'
    data=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(38,N))
    truth=np.empty((38,2,1201))
    sec=np.linspace(0,1,1201); time=np.arange(N)/(N-1)
    fixed=set(rng.choice(38,13,replace=False))
    examples=[]
    for ch,name in enumerate(CHANNELS):
        white=rng.standard_normal(N)
        # Finite-band 1/f approximation: weighted bank of four Butterworth
        # low-pass sections, followed by the prescribed 0.5–70 Hz band limit.
        pink=sum(np.sqrt(fc)*signal.sosfilt(signal.butter(4,fc,fs=FS,output='sos'),white)/fc
                 for fc in [1,4,16,64])
        pink=signal.sosfiltfilt(signal.butter(4,[.5,70],fs=FS,btype='bandpass',output='sos'),pink)
        pink/=np.std(pink)
        anterior=ch<21
        alpha_dir=0 if ch in fixed else (1 if anterior else -1)
        beta_dir=1 if 14<=ch<21 else (-1 if ch>=28 else 0)
        total=.5*pink; components=[.5*pink]
        for band,center,delta,direction,weight in [
                ('theta',rng.uniform(5.3,5.7),rng.uniform(.4,1.2),rng.choice([-1,0,1]),1.),
                ('alpha',rng.uniform(9.6,10.4),rng.uniform(1.5,3.1),alpha_dir,.7),
                ('beta',rng.uniform(19,24),rng.uniform(2,6),beta_dir,.5)]:
            dmag=-direction if band=='beta' else direction
            anchors=np.linspace(0,1,61)
            wobble=np.interp(sec,anchors,rng.normal(0,.045,61))
            freq=center+direction*delta*(sec-.5)+wobble
            gain=rng.uniform(.8,1.4)
            mag=gain*(1+dmag*rng.uniform(.55,1.20)*(sec-.5))+np.interp(sec,anchors,rng.normal(0,.014,61))
            rad=.986+.008*(mag/gain-1)
            # Set unit-innovation scaling by the stationary variance of the AR(2)
            # so the prescribed mag is the local RMS in the slow-change limit.
            ar1=2*rad*np.cos(2*np.pi*freq/FS)
            drive=mag*np.sqrt((1-rad**2)*((1+rad**2)**2-ar1**2)/(1+rad**2))
            comp=resonator(np.interp(time,sec,freq),np.interp(time,sec,rad),
                           rng.normal(size=N)*np.interp(time,sec,drive))
            total+=weight*comp
            components.append(weight*comp)
            if band=='alpha':
                truth[ch]=[freq,weight*mag]
        data[ch]=total
        if ch in (3,17,36):
            ix=np.r_[0:500,N-500:N]
            examples.append(np.array([total[ix]]+[v[ix] for v in components]))
    data.flush(); np.save(CACHE/f'truth-{dataset}.npy',truth)
    if dataset==0: np.save(CACHE/'components.npy',examples)
    return data

def filtered(data,lo,hi,order):
    sos=signal.butter(order,[lo,hi],btype='bandpass',fs=FS,output='sos')
    return np.asarray([signal.sosfiltfilt(sos,row).astype('f4') for row in data])
def resample(data,fs):
    g=math.gcd(fs,FS)
    return signal.resample_poly(data,fs//g,FS//g,axis=-1).astype('d')
def standardize(y): return (y-y.mean(axis=1,keepdims=True))/y.std(axis=1,ddof=1,keepdims=True)
def calibrate(y,fs,seed,quick=False):
    train=np.ascontiguousarray(y[:,:60*fs]); scale=max(np.mean(train**2),1e-8)
    # All of R,Q,P0 have a common scale invariance; fix R to signal variance.
    # Search log ratios Q/R, P0/R, initial Hz and log damping. Independent
    # evolutionary initialization; explicit local bounds replace unbounded search.
    bounds=[(-5,3),(-2,6),(6,14),(-3,2)]
    def unpack(v): return np.array([scale,scale*10**v[0],2*np.pi*v[2],10**v[3],scale*10**v[1]])
    def objective(v):
        p=unpack(v)
        val=np.mean([track(s,fs,p) for s in train])
        return val if np.isfinite(val) else 1e6
    result=optimize.differential_evolution(objective,bounds,popsize=3,maxiter=4 if not quick else 1,
                                            seed=seed,polish=False,x0=[0,2,10,0])
    local=optimize.minimize(objective,result.x,bounds=bounds,method='L-BFGS-B',
                           options={'maxiter':12 if not quick else 4})
    return unpack(local.x if local.fun<=result.fun else result.x)

def robust_slope(y,fs):
    """Bisquare IRLS, slope per hour and approximate two-sided Wald p value."""
    n=len(y); t=np.linspace(-1,1,n); intercept=y.mean(); slope=3*np.mean(t*y)*(n-1)/(n+1)
    for _ in range(35):
        residual=y-(intercept+slope*t)
        # Leverage adjustment matches the two-column (constant, time) design.
        adjusted=residual/np.sqrt(1-(1+3*t*t*(n-1)/(n+1))/n)
        sigma=np.median(np.abs(adjusted-np.median(adjusted)))/.67448975
        if sigma<1e-14: break
        u=adjusted/(4.685*sigma)
        weight=np.square(np.maximum(0,1-u*u))
        mean_t=(weight*t).sum()/weight.sum(); mean_y=(weight*y).sum()/weight.sum()
        swxx=np.sum(weight*(t-mean_t)**2)
        new_slope=np.sum(weight*(t-mean_t)*(y-mean_y))/swxx
        new_intercept=mean_y-new_slope*mean_t
        change=max(abs(slope-new_slope),abs(intercept-new_intercept))
        intercept,slope=new_intercept,new_slope
        if change<1e-7*max(1,abs(intercept),abs(slope)): break
    # Sandwich variance for estimating equation (no temporal-dependence correction).
    res=y-intercept-slope*t
    if sigma<1e-14: p=float(slope==0)
    else:
        u=res/(4.685*sigma); keep=abs(u)<1
        prime=np.where(keep,(1-u*u)*(1-5*u*u),0)
        psi=np.where(keep,res*(1-u*u)**2,0)
        mat=np.array([[prime.sum(),sumfast(prime*t)],[sumfast(prime*t),sumfast(prime*t*t)]])
        inv=np.linalg.pinv(mat)
        se=np.sqrt(np.sum(((inv[1,0]+inv[1,1]*t)*psi)**2))
        p=2*stats.norm.sf(abs(slope)/max(se,1e-16))
    return slope*7200*fs/(n-1),p

def sumfast(a): return np.sum(a)

def measure(y,fs,params,truth,full=True):
    slopes=np.empty((3,2,38)); p=np.empty_like(slopes)
    for c,s in enumerate(y):
        f,a=track(s,fs,params,True)
        analytic=signal.hilbert(s)
        hf=np.diff(np.unwrap(np.angle(analytic)))*fs/(2*np.pi)
        stride=1 if full else max(1,fs//10)
        for method,traces in enumerate([truth[c],(f,a),(hf,np.abs(analytic))]):
            for feature,z in enumerate(traces):
                if method==0:
                    # The profiles are piecewise linear at one-second knots;
                    # upsample for the full S3b fit and match the grid rate otherwise.
                    hz=fs/stride
                    z=np.interp(np.arange(0,len(s),stride)/fs,np.arange(1201),z)
                else:
                    z=z[::stride]; hz=fs/stride
                slopes[method,feature,c],p[method,feature,c]=robust_slope(z,hz)
    correlations=np.array([[stats.pearsonr(slopes[0,j],slopes[m,j]).statistic for j in range(2)] for m in (1,2)])
    return correlations,slopes,p

def representative(dataset):
    import time
    data=np.load(CACHE/f'eeg-{dataset}.npy',mmap_mode='r')
    truth=np.load(CACHE/f'truth-{dataset}.npy')
    y=resample(filtered(data,6,14,5),120)
    params=calibrate(y,120,42000+dataset)
    corr,slopes,p=measure(y,120,params,truth,full=True)
    np.savez(CACHE/f'rep-{dataset}.npz',corr=corr,slopes=slopes,p=p,params=params)
    if dataset==0:
        from scipy.io import savemat
        savemat(CACHE/'rep-octave-input.mat',dict(y=y,params=params))
    print(dataset,corr,flush=True)
