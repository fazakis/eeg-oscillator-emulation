"""Predict EKF-like frequency and amplitude, without calibration or an EKF."""
import argparse
from pathlib import Path
import numpy as np
from features import features,preprocess
HERE=Path(__file__).resolve().parent

def predict(eeg, model='Forest', rate=500, prepared=False, device='cpu'):
    x=np.asarray(eeg)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite channels-by-samples EEG.')
    if prepared:
        if rate!=120: raise ValueError('Prepared input must be 6–14 Hz at 120 Hz.')
        x=np.asarray(x,dtype='f4')
    else:
        x=preprocess(x,rate)
    if model=='GP':
        import torch
        from gaussian import FeatureGP
        state=torch.load(HERE/'gp.pt',map_location=device,weights_only=True)
        net=FeatureGP(state).eval()
        return np.stack([net.predict_features(features(row)).T for row in x])
    if model in ('TCN','LSTM','CNN'):
        import torch
        from network import WaveTCN,predict_wave
        from cnn import WaveCNN
        from recurrent import WaveLSTM,predict_recurrent
        bundle=torch.load(HERE/f'{model.lower()}.pt',map_location=device,weights_only=True)
        net={'CNN':WaveCNN,'TCN':WaveTCN,'LSTM':WaveLSTM}[model]().to(device).eval()
        net.load_state_dict(bundle['weights'])
        # Limit memory for long multichannel recordings.
        rows=[]
        for first in range(0,len(x),8):
            data=torch.as_tensor(x[first:first+8],device=device)
            if model!='LSTM':
                pred=predict_wave(net,data,bundle['mean'],bundle['sd'],device)
            else:
                pred=predict_recurrent(net,data,bundle['mean'],bundle['sd'])
            rows.append(pred.cpu().numpy())
        return np.concatenate(rows)
    import joblib
    estimator,scaler=joblib.load(HERE/f'{model}.joblib')
    return np.stack([scaler.inverse_transform(estimator.predict(features(row))).T for row in x])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',help='channels x samples .npy; amplitude scale must be compatible with training')
    parser.add_argument('output',help='output .npz')
    parser.add_argument('--model',choices=['Forest','Ridge','TCN','LSTM','GP','CNN'],default='Forest')
    parser.add_argument('--rate',type=int,default=500)
    parser.add_argument('--prepared',action='store_true',help='input is already filtered at 6–14 Hz and resampled to 120 Hz')
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    args=parser.parse_args()
    out=predict(np.load(args.input,allow_pickle=False),args.model,args.rate,args.prepared,args.device)
    np.savez(args.output,frequency_hz=out[:,0],amplitude=out[:,1],sampling_rate=120)
