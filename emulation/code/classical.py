from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from features import features
from score import WORK,DATA,score

def run(d):
    ids=[i for i in range(100) if i!=d]
    x=np.concatenate([np.load(DATA/f'train{i}.npz')['x'] for i in ids])
    y=np.concatenate([np.load(DATA/f'train{i}.npz')['y'] for i in ids])
    scaler=StandardScaler().fit(y)
    target=scaler.transform(y)
    models={'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)),
            'Forest':RandomForestRegressor(n_estimators=20,max_depth=17,min_samples_leaf=4,max_features=.85,max_samples=.7,n_jobs=3,random_state=905)}
    for name,model in models.items():
        model.fit(x,target)
        if d is None: joblib.dump((model,scaler),WORK/f'{name}.joblib',compress=3)
    if d is not None:
        raw=np.load(DATA/f'x{d}.npy',mmap_mode='r')
        predictions={name:np.empty((38,2,144000),dtype='f4') for name in models}
        for ch,row in enumerate(raw):
            xx=features(row)
            for name,model in models.items():
                predictions[name][ch]=scaler.inverse_transform(model.predict(xx)).T
        for name,pred in predictions.items(): score(d,name,pred)
    print('classical completed',d,flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool: list(pool.map(run,list(range(100))+[None]))
