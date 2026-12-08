from base import *
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path[:0]=[str(S/'code'),str(R/'code')]
from features import features
def real_gpu():
 import torch,test_models as tm
 from recurrent import predict_recurrent
 from network import predict_wave
 tm.load(['GP','CNN','TCN','LSTM'])
 for id in ids[:109]:
  _,x,y,m,lens=paths(id);data={n:[] for n in tm.LOADED}
  for a,b in bounds(lens):
   raw=x[:,a:b];truth=y[:,:,a:b];inp=torch.tensor(np.ascontiguousarray(raw),device=tm.DEVICE)
   ft=np.concatenate([features(row) for row in raw])
   for name,est in tm.LOADED.items():
    if name=='GP':pred=est.predict_features(ft).reshape(64,b-a,2).transpose(0,2,1)
    else:
     net,mean,sd=est
     vals=predict_recurrent(net,inp,mean,sd) if name=='LSTM' else predict_wave(net,inp,mean,sd,tm.DEVICE)
     pred=vals.cpu().numpy()
    data[name].append(errbin(pred,truth))
  for name,vals in data.items():save(id,name,sse=np.concatenate(vals,axis=1))
def syn_gpu():
 import torch
 from train_gp import fit
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 for id in ids[109:]:
  i,x,y,_,lens=paths(id)
  model=fit([k for k in range(100) if k!=i])
  ss=np.zeros((2,1200))
  for ch,row in enumerate(x):
   pred=model.predict_features(features(row)).T
   ss+=errbin(pred[None],y[ch:ch+1])
  save(id,'GP',sse=ss)
  for n in ('TCN','LSTM','CNN'):
   pred=np.load(S/f'pred/{n}-{i}.npy',mmap_mode='r')
   ss=sum(errbin(pred[ch:ch+1],y[ch:ch+1]) for ch in range(len(x)))
   save(id,n,sse=ss)
models=None
def classical(id):
 import joblib
 from sklearn.preprocessing import StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 from sklearn.ensemble import RandomForestRegressor
 global models
 i,x,y,m,lens=paths(id)
 if m:
  if models is None:models={n:joblib.load(S/f'code/{n}.joblib') for n in ('Forest','Ridge')}
  est=models
 else:
  samples=[dict(np.load(S/f'data/train{k}.npz')) for k in range(100) if k!=i]
  train=np.concatenate([r['x'] for r in samples]);target=np.concatenate([r['y'] for r in samples]);del samples
  sc=StandardScaler().fit(target);target=sc.transform(target)
  est={n:(model.fit(train,target),sc) for n,model in [
   ('Ridge',make_pipeline(StandardScaler(),Ridge(alpha=1.))),
   ('Forest',RandomForestRegressor(n_estimators=20,max_depth=17,min_samples_leaf=4,max_features=.85,max_samples=.7,n_jobs=1,random_state=905))]}
  del train,target
 ss={k:np.zeros((2,x.shape[1]//120)) for k in est}
 for a,b in bounds(lens):
  for c,row in enumerate(x[:,a:b]):
   ft=features(row)
   for n,(model,sc) in est.items():
    if n=='Forest':model.n_jobs=1
    v=sc.inverse_transform(model.predict(ft)).T
    if not m:v=v.astype('f4')
    ss[n][:,a//120:b//120]+=errbin(v[None],y[c:c+1,:,a:b])
 for n,v in ss.items():save(id,n,sse=v)
if __name__=='__main__':
 tag=sys.argv[1]
 if tag=='synth':syn_gpu()
 elif tag=='real':real_gpu()
 else:
  with ProcessPoolExecutor(5) as pool:list(pool.map(classical,ids[109:]+ids[:109]))
