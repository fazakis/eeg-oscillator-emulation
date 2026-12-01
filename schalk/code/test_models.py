from common import *
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
import time,json
from concurrent.futures import ProcessPoolExecutor
from features import features
DATA=ROOT/'prepared'
SCORE=ROOT/'scores'
LOADED={}
def load(names):
    if 'Forest' in names:
        import joblib
        for n in names:
            model,scaler=joblib.load(MODELS/f'{n}.joblib')
            if n=='Forest': model.n_jobs=1
            LOADED[n]=(model,scaler)
    else:
        import torch
        from gaussian import FeatureGP
        from cnn import WaveCNN
        from recurrent import WaveLSTM
        from network import WaveTCN
        torch.set_num_threads(1)
        for n in names:
            state=torch.load(MODELS/f'{n.lower()}.pt',map_location=DEVICE,weights_only=True)
            if n=='GP': LOADED[n]=FeatureGP(state).eval()
            else:
                net={'TCN':WaveTCN,'LSTM':WaveLSTM,'CNN':WaveCNN}[n]().to(DEVICE).eval()
                net.load_state_dict(state['weights']); LOADED[n]=(net,state['mean'],state['sd'])
def evaluate(s,names):
    tag='neural' if 'GP' in names else 'linear'
    out=SCORE/f'{tag}-{s}.npz'
    if out.exists(): return
    while not (DATA/f'meta{s}.json').exists():time.sleep(2)
    meta=json.loads((DATA/f'meta{s}.json').read_text())
    x=np.load(DATA/f'x{s}.npy',mmap_mode='r');y=np.load(DATA/f'y{s}.npy',mmap_mode='r')
    if not LOADED:load(names)
    metrics=np.zeros((len(names),64,2,2))
    var=np.array([np.sum((v.astype('d')-v.mean(axis=-1,dtype='d')[:,None])**2,axis=-1) for v in y])
    snippet={}
    start=0
    for run,length in enumerate(meta['lengths'],3):
        end=start+length
        raw=x[:,start:end]; truth=y[:,:,start:end]
        if tag=='neural':
            import torch
            from network import predict_wave
            from recurrent import predict_recurrent
            inp=torch.tensor(np.ascontiguousarray(raw),device=DEVICE)
        for m,name in enumerate(names):
            if name in ('Ridge','Forest','GP'):
                if m==0: ft=np.concatenate([features(row) for row in raw])
                if name=='GP':pred=LOADED[name].predict_features(ft)
                else:
                    estimator,scaler=LOADED[name]
                    pred=scaler.inverse_transform(estimator.predict(ft))
                pred=pred.reshape(64,length,2).transpose(0,2,1)
            else:
                net,mean,sd=LOADED[name]
                if name=='LSTM':vals=predict_recurrent(net,inp,mean,sd)
                else:vals=predict_wave(net,inp,mean,sd,DEVICE)
                pred=vals.cpu().numpy()
            assert pred.shape==truth.shape and np.isfinite(pred).all()
            err=pred.astype('d')-truth
            metrics[m,:,:,0]+=np.square(err).sum(axis=-1)
            metrics[m,:,:,1]+=err.sum(axis=-1)
            if s==1 and run==4:
                c=meta['labels'].index('C3')
                snippet[name]=pred[c,:,1200:1680];snippet['EKF']=truth[c,:,1200:1680]
        start=end
    assert start==x.shape[1]
    np.savez(out,metrics=metrics,var=var,names=names,n=start,**snippet)
    print('Scored',tag,s,flush=True)
def classical(s):evaluate(s,['Ridge','Forest'])
if __name__=='__main__':
    if sys.argv[-1]=='gpu':
        for s in range(1,110):evaluate(s,['GP','CNN','TCN','LSTM'])
    else:
        with ProcessPoolExecutor(10) as p:list(p.map(classical,range(1,110)))
