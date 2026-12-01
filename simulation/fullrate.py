from simulation import *
from functools import lru_cache
native=ct.CDLL(str(CACHE/'robust.so')).slope_full
native.argtypes=[D,ct.c_int,ct.c_double];native.restype=ct.c_double
def slope(x,fs):
    x=np.ascontiguousarray(x,dtype='d')
    return native(ptr(x),len(x),fs)

@lru_cache(maxsize=32)
def ground(d,fs):
    gt=np.load(CACHE/f'truth-{d}.npy');t=np.arange(SEC*fs)/fs
    return np.array([[slope(np.interp(t,np.arange(1201),profile),fs) for profile in ch] for ch in gt]).T

def correlations(d,y,fs,params):
    gt=ground(d,fs); values=[]
    for a in y:
        f,mag=track(a,fs,params,True)
        analytic=signal.hilbert(a)
        hf=np.diff(np.unwrap(np.angle(analytic)))*fs/(2*np.pi)
        values.append([slope(v,fs) for v in [f,mag,hf,np.abs(analytic)]])
    return np.array([np.corrcoef(gt[k%2],v)[0,1] for k,v in enumerate(np.array(values).T)]).reshape(2,2)
