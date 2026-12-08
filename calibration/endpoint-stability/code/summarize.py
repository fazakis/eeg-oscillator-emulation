from pathlib import Path
import numpy as np
from collections import Counter
import csv, sys
from io import StringIO
from score import fits,best,prior,dest
ids=[f'S{s:03}' for s in range(1,110,12)]+[str(s) for s in (21000,21025,21050,21075,21099)]
def load(name):
    return np.loadtxt(name,delimiter=',',ndmin=2)
def pairs(kind,id):
    return np.loadtxt(dest/f'pairs_{kind}_{id}.csv',delimiter=',',skiprows=1,ndmin=2)
def fmt(x):
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return 'N/A'
    return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x)
def grid(headers,data):
    r=[[fmt(i) for i in row] for row in [headers,*data]]
    widths=list(map(lambda c:max(map(len,c)),zip(*r)))
    return '\n'.join('  '.join(x.rjust(w) for x,w in zip(row,widths)) for row in r)
def savecsv(name,headers,data):
    with open(name,'w') as f:w=csv.writer(f);w.writerow(headers);w.writerows(data)
ref=[];near=[];halves=[];hm=[];pt=[];allfits=[];acc={};status=Counter();hpar=[];ntrace=0
for id in ids:
    fs=fits(id,0); b=best(fs); z=pairs('minute',id); h=pairs('half',id)[0]
    assert z[0,0]==0 and z[0,1]==b[0] and h[2]==z[0,2]
    amp='uV' if id[0]=='S' else 'AU'
    ref.append([id,amp,int(b[0]),b[11],*z[0,3:]])
    nf=[]
    for tol in (0.0001,0.001):
        keys=set(fs[fs[:,12]<=b[12]*(1+tol),0])
        eligible=np.array([r for r in z if r[0] in keys and r[1] in keys]).reshape(-1,7)
        assert len(eligible)==len(keys)*(len(keys)-1)//2
        a=eligible[:,3:]; m=a.max(0) if len(a) else np.full(4,np.nan);nf.append(m)
        witnesses=['%d/%d'%tuple(eligible[j,:2]) for j in a.argmax(0)] if len(a) else ['N/A']*4
        near.append([id,amp,tol*100,len(keys),len(eligible),*m,*witnesses])
        pt.extend([[id,amp,tol*100,*row] for row in eligible])
    results=[]
    for k in (1,2):
        a=fits(id,k); assert a.shape==(15,18)
        results.append(best(a));status.update(a[:,13].astype(int).tolist())
        allfits.extend([[id,k,*row] for row in a])
    e,f=results;fold=max(e[11],f[11])/min(e[11],f[11]); hpar.append(fold)
    halves.append([id,amp,e[11],f[11],fold,*h[3:]])
    hm.append([id,amp,int(e[0]),e[12],int(f[0]),f[12],int(h[2])])
    acc[id]=np.stack([z[0,3:],*nf,h[3:]])
    for kind in ('minute','half'):
        check=load(f'checks/parity_{kind}_{id}.csv')
        assert np.all(check[:,1:3]<=1e-8*check[:,3:5]);ntrace+=len(check)
    assert np.max(load(f'checks/halfcost_{id}.csv')[:,-1])<1e-9
fh=['case','half','start',*['start_'+s for s in ['R','Q','omega','alpha','P0']],*['end_'+s for s in ['R','Q','omega','alpha','P0']],'ratio','objective','status','iterations','sqp_nf','objective_calls','calls_with_nonfinite_channels']
savecsv('half-endpoints.csv',fh,allfits)
metrics=['RMSE_Hz','RMSE_amp','Max_Hz','Max_amp']
nearHeader=['case','amp','% band','n fits','n pairs',*metrics,'pair(fR)','pair(aR)','pair(fMax)','pair(aMax)']
refHeader=['case','amp','start','best Q/R',*metrics]
halfHeader=['case','amp','Q/R 1st','Q/R 2nd','fold',*metrics]
savecsv('per-case-reference.csv',refHeader,ref);savecsv('per-case-pairwise.csv',nearHeader,near);savecsv('per-case-halves.csv',halfHeader,halves)
savecsv('all-pairwise.csv',['id','amplitude_unit','band_pct','start_a','start_b','channel_samples',*metrics],pt)
parts=['EKF calibration stability | 10 Schalk participants and 5 synthetic recordings',
'All RMSEs pool every scored channel-sample within a case. Max is the largest absolute sample difference. Amplitude is in microvolts for Schalk and arbitrary units for synthetic: there is no physical conversion for the latter. The cost bands are relative percentages above the lowest observed cost within that case, not confidence intervals. No claim is made about a global optimum.',
'1. Best uncapped full-minute endpoint versus paper\'s capped reference',
grid(refHeader,ref),'Schalk RMSEs expressed as multiples of published Schalk median RMSEs (1 = same magnitude). Not comparisons against individual model traces:',
grid(['case','freq/fixed 0.0798 Hz','freq/RF 0.138 Hz','amp/fixed 0.000714 uV','amp/GP 0.0747 uV'],[[r[0],r[4]/.0798,r[4]/.138,r[5]/.000714,r[5]/.0747] for r in ref[:10]]),
'2. Near-optimal endpoints: largest actual pairwise RMSE and peak, separately by metric. Pair columns give the start IDs that attain those four maxima; they can be different pairs.',
grid(nearHeader,near),'3. Best first-30 s vs best second-30 s fits, compared on exactly the same scored data',
grid(halfHeader,halves),grid(['case','amp','start 1st','J 1st','start 2nd','J 2nd','scored ch-samples'],hm)]
summ=[]
for grp,subset,amp_tol in [('Schalk',ids[:10],.0000714),('synthetic',ids[10:],.000000662)]:
 g=np.stack([acc[id] for id in subset]); thresholds=[.00798,amp_tol]*2
 for j,kind in enumerate(['uncapped/capped','near 0.01%','near 0.1%','half/half']):
    a=g[:,j];a=a[np.isfinite(a).all(axis=1)]; flag=a<thresholds
    summ.append([grp,kind,len(a),*np.median(a,axis=0),*a[:,2:].max(axis=0),*flag.sum(axis=0),flag.all(1).sum()])
parts+=['Across cases: median of case-level metrics; peak across cohort; numbers of cases passing strict tolerance for each metric (and for all four). For near-optimality these metrics refer to the worst pair for each output in each case.',
grid(['group','comparison','evaluable','median RFreq','median RAmp','median peak F','median peak A','largest peak F','largest peak A','pass RF','pass RA','pass peakF','pass peakA','pass all'],summ),
'Half ratios within factor 2: Schalk %d/10, synthetic %d/5.'%(sum(v<=2 for v in hpar[:10]),sum(v<=2 for v in hpar[10:])),
f'Validation: all capped replays agreed with archived teacher traces within the frozen tolerance. {ntrace} selected case/endpoint checks (including capped) passed the literal Octave trace test; all 30 winning half costs passed the full-input literal objective check. Half-fit termination codes: {dict(sorted(status.items()))}; 101 = normal termination, 104 = small step, 103 = iteration limit, 102 = BFGS update failure.',
'Frozen protocol',Path('protocol.txt').read_text()]
Path('endpoint-stability.txt').write_text('\n\n'.join(parts))
print('\n'.join(parts[-5:-2]))
print('near set sizes',Counter((row[2],row[3]) for row in near))
