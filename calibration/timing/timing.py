"""One pinned CPU thread, five prespecified equally spaced IDs. Full scoring segments, one model at a time."""
from baselines import HOME,REAL,OUT,PARAMS,track,np,json,sys
import time, csv
sys.path.insert(0,str(HOME/'schalk/code'))
from common import read_run,ROOT,MODELS
from features import features,preprocess
from simulation import calibrate
from network import predict_wave,WaveTCN
from recurrent import predict_recurrent,WaveLSTM
from cnn import WaveCNN
from gaussian import FeatureGP
import joblib, torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
networks={}
for name,cls in [('CNN',WaveCNN),('TCN',WaveTCN),('LSTM',WaveLSTM),('GP',FeatureGP)]:
    weights=torch.load(MODELS/f'{name.lower()}.pt',map_location='cpu',weights_only=True)
    if name=='GP': gp=cls(weights).eval()
    else:
        model=cls().eval()
        model.load_state_dict(weights['weights'])
        networks[name]=(model,weights['mean'],weights['sd'])
classic={n:joblib.load(MODELS/f'{n}.joblib') for n in ('Ridge','Forest')}
classic['Forest'][0].n_jobs=1
fixed=np.median(PARAMS,axis=0)
for sid in (list(map(int,sys.argv[1:])) or [1,28,55,82,109]):
    file=OUT/f'timing-{sid}.csv'
    if file.exists():continue
    meta=json.loads((REAL/f'meta{sid}.json').read_text())
    x=np.load(REAL/f'x{sid}.npy')
    raw,_,fs=read_run(sid,3,60)
    sel=meta['selected']
    if sel:
        with np.load(ROOT/f'ica/{sid:03d}.npz') as d:
            raw-=d['mix'][:,sel]@(d['unmix'][sel]@(raw-d['mu'][:,None]))
    cal=preprocess(raw,fs).astype(float)*meta['gain']
    times={}
    tic=time.perf_counter()
    pars=calibrate(cal,120,42000+sid)
    times['Calibration']=time.perf_counter()-tic
    # Saved parameters define the published teacher; timing covers the same optimizer.
    for name in ['Calibrated EKF','Fixed EKF','Ridge','Forest','GP','CNN','TCN','LSTM']:
        tic=time.perf_counter();pos=0
        for n in meta['lengths']:
            seg=x[:,pos:pos+n]; pos+=n
            for batch in np.array_split(seg,8):
                if name in ('Calibrated EKF','Fixed EKF'):
                    result=[track(row,120,meta['params'] if name=='Calibrated EKF' else fixed,True) for row in batch]
                elif name in ('Ridge','Forest','GP'):
                    ft=np.concatenate([features(row) for row in batch])
                    if name=='GP':result=gp.predict_features(ft)
                    else:
                        est,scale=classic[name];result=scale.inverse_transform(est.predict(ft))
                else:
                    inp=torch.from_numpy(np.ascontiguousarray(batch))
                    model,mu,sd=networks[name]
                    result=predict_recurrent(model,inp,mu,sd) if name=='LSTM' else predict_wave(model,inp,mu,sd,'cpu')
        times[name]=time.perf_counter()-tic
        print(sid,name,times[name],flush=True)
    with file.open('w') as f:
        writer=csv.writer(f);writer.writerow(['participant','operation','seconds'])
        writer.writerows((sid,k,v) for k,v in times.items())
