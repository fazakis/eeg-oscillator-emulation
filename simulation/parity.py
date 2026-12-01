from scipy.io import loadmat
from simulation import *
import json
def compare():
    data=loadmat(CACHE/'rep-octave-input.mat'); y=data['y']; params=data['params'].ravel()
    errors=[]; slopes=[]
    for c in range(38):
        upstream=loadmat(CACHE/f'octave-{c+1:02}.mat')['out']
        f,a=track(y[c],120,params,True)
        errors.append([max(abs(f-upstream[1])),max(abs(a-upstream[0]))])
        slopes.append([robust_slope(upstream[j],120)[0] for j in [1,0]])
    truth=np.load(CACHE/'rep-0.npz')['slopes'][0]
    corr=[np.corrcoef(v,w)[0,1] for v,w in zip(truth,np.array(slopes).T)]
    result={'channels':38,'samples_per_channel':len(f),'max_abs_error':np.max(errors,axis=0).tolist(),
            'original_octave_correlations':corr}
    if not np.allclose(corr,np.load(CACHE/'rep-0.npz')['corr'][0],atol=1e-6):
        raise ValueError(result)
    (CACHE/'parity.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': compare()
