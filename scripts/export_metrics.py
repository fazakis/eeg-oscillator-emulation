"""Export derived metrics after rerunning the synthetic and real experiments."""
from pathlib import Path
import csv, io, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'emulation/scores'
OUT=ROOT/'outputs'
OUT.mkdir(exist_ok=True)
CHANNELS='F5 F3 F1 Fz F2 F4 F6 FC5 FC3 FC1 FCz FC2 FC4 FC6 C5 C3 C1 Cz C2 C4 C6 CP5 CP3 CP1 CPz CP2 CP4 CP6 P5 P3 P1 Pz P2 P4 P6 O1 Oz O2'.split()
names=['Ridge','Forest','TCN','LSTM','GP','CNN']
labels=['Ridge','Random forest','TCN','LSTM','Approx. GP','CNN']
targets=['Frequency','Amplitude']
colors=['#326f87','#956022','#704394','#237a4e','#bc4051','#3153ae']

scores=np.zeros((len(names),100,2,5))
slopes=np.zeros((len(names),100,2,38))
csvfold=io.StringIO(); fold=csv.writer(csvfold)
fold.writerow(['model','test_seed','target','nmse','rmse','slope_r_vs_ekf','slope_mae_per_hour_vs_ekf','slope_r_vs_ground_truth','ekf_slope_r_vs_ground_truth'])
csvch=io.StringIO(); chwriter=csv.writer(csvch)
chwriter.writerow(['model','test_seed','channel','target','sum_squared_errors','ekf_centered_sum_squares','nmse','ml_slope_per_hour','ekf_slope_per_hour','true_slope_per_hour'])
for m,name in enumerate(names):
    for d in range(100):
        a=np.load(RESULTS/f'{name}-{d}.npy').reshape(38,2,8)
        assert (a[:,:,0]==d).all() and (a[:,:,1]==np.arange(38)[:,None]).all() and (a[:,:,2]==np.arange(2)).all()
        assert np.isfinite(a).all() and (a[:,:,4]>0).all()
        for k in range(2):
            err,var,p,e,g=a[:,k,3:].T
            slopes[m,d,k]=p
            val=[err.sum()/var.sum(),np.sqrt(err.sum()/(144000*38)),np.corrcoef(p,e)[0,1],np.mean(abs(p-e)),np.corrcoef(p,g)[0,1]]
            scores[m,d,k]=val
            fold.writerow([labels[m],21000+d,targets[k],*val,np.corrcoef(e,g)[0,1]])
            for c in range(38):
                chwriter.writerow([labels[m],21000+d,CHANNELS[c],targets[k],err[c],var[c],err[c]/var[c],p[c],e[c],g[c]])
assert np.isfinite(scores).all()


(OUT/'synthetic.csv').write_bytes(csvfold.getvalue().encode())
(OUT/'synthetic-channels.csv').write_bytes(csvch.getvalue().encode())
models=names
ROOT=ROOT/'schalk'
subjects=range(1,110)
nsub=len(subjects);real=np.empty((6,nsub,2));rmse=np.empty_like(real);synth=np.empty((6,100,2))
def stream(headers):
    buf=io.StringIO();wr=csv.writer(buf);wr.writerow(headers);return buf,wr
sb,sw=stream(['subject','model','output','nmse','rmse_scaled','rmse_hz_or_microvolts','squared_error_sum','centered_ekf_sum_squares','samples_per_channel','channels'])
cb,cw=stream(['subject','channel','model','output','squared_error_sum','centered_ekf_sum_squares','samples','nmse'])
qb,qw=stream(['subject','native_hz','scored_seconds','calibration_rms_microvolts','gain','ica_iterations','ica_candidates_zero_based','removed_eye_components_zero_based','teacher_params'])
traces={};metas=[];n_candidates=0;removed=0;max_iter=0
for i,s in enumerate(subjects):
    meta=json.loads((ROOT/f'prepared/meta{s}.json').read_text());metas.append(meta)
    ic=np.load(ROOT/f'ica/{s:03d}.npz')
    removed+=len(meta['selected']);n_candidates+=len(ic['cand']);max_iter=max(max_iter,int(ic['iterations']))
    n=sum(meta['lengths']);assert len(meta['lengths'])==12 and len(meta['labels'])==64
    qw.writerow([s,','.join(map(str,sorted(set(meta['native'])))),n/120,meta['raw_rms'],meta['gain'],ic['iterations'],','.join(map(str,ic['cand'])),','.join(map(str,meta['selected'])),json.dumps(meta['params'])])
    truth=np.load(ROOT/f'prepared/y{s}.npy',mmap_mode='r')
    # Verify centered denominator independently for each channel and output.
    denominator=np.stack([np.var(ch,axis=-1,dtype='d')*n for ch in truth])
    for group in ('linear','neural'):
        z=np.load(ROOT/f'scores/{group}-{s}.npz')
        np.testing.assert_allclose(z['var'],denominator,rtol=1e-12,atol=1e-12)
        assert z['n']==n
        for j,name in enumerate(z['names']):
            m=models.index(name);error=z['metrics'][j,:,:,0]
            assert error.shape==(64,2) and np.isfinite(error).all() and error.min()>=0
            total=error.sum(0);var=denominator.sum(0)
            real[m,i]=total/var
            rmse[m,i]=np.sqrt(total/(64*n))
            physical=rmse[m,i]/[1,meta['gain']]
            for k,t in enumerate(targets):
                sw.writerow([s,name,t,real[m,i,k],rmse[m,i,k],physical[k],total[k],var[k],n,64])
                for c,ch in enumerate(meta['labels']):
                    den=denominator[c,k]
                    cw.writerow([s,ch,name,t,error[c,k],den,n,error[c,k]/den if den>0 else ''])
            if s==1:
                traces[name]=z[name]
                if 'EKF' in traces:np.testing.assert_array_equal(traces['EKF'],z['EKF'])
                traces['EKF']=z['EKF']
assert np.isfinite(real).all() and (real>0).all()
assert max_iter<300 # otherwise inspect convergence

for filename, buf in [('schalk',sb),('schalk-channels',cb),('schalk-ica',qb)]:
    (OUT/(filename+'.csv')).write_bytes(buf.getvalue().encode())
