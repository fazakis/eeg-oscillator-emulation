from pathlib import Path
import numpy as np,csv,json
from scipy.stats import spearmanr
root=Path.cwd().parents[1];aud=root/'calibration';base=aud/'all-startup';dest=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(open(p)))
def write(n,h,rows):
 with open(dest/n,'w') as f:w=csv.writer(f);w.writerow(h);w.writerows(rows)
curves=[];B=[];stats=[];raw=[]
pairs={(r['case'],r['model'],r['output']):r for r in read(base/'results/common-precision-pairs.csv')}
synth=Path.cwd().parents[1]/'emulation/data'
rf=np.median([np.load(synth/f'ref{i}.npz')['params'][0] for i in range(100)])
for i in range(1,110):
 id=f'S{i:03}';d=np.load(base/f'bins/{id}-den.npz');L=d['lens']//120
 v=[np.load(base/f'bins/{id}-Fixed.npz')['sse'][0],np.load(aud/f'retest-proxies/rows/{id}.npz')['se'][0,0],np.load(base/f'bins/{id}-UncappedRetest.npz')['sse'][0]]
 for j,(a,b) in enumerate(zip(np.r_[0,np.cumsum(L)[:-1]],np.cumsum(L))):
  if not j:continue
  for k,e in enumerate(v):
   bins=e[a:b]/(64*120);late=np.median(bins[60:]) if len(bins)>60 else np.nan;raw.append([id,j+3,k,late,*(bins[:60]/late if late>0 else np.full(60,np.nan))])
 if (i-1)%12:
  r=pairs[id,'Fixed','frequency'];r1=json.loads((Path.cwd().parents[1]/f'schalk/prepared/meta{i}.json').read_text())['params'][0];r2=d['p2'][0]
  B.append([id,r1,r2,rf,abs(np.log(r2/r1)),abs(np.log(rf/r1)),float(r['matched_retest_NMSE']),float(r['matched_NMSE']),float(r['times_retest'])])
write('late-normalized-runs.csv',['case','run','method_index','late_MSE',*[f'bin{i}' for i in range(60)]],raw)
for k,name in enumerate(['Fixed','Capped retest','Uncapped retest']):
 x=np.array([r[4:] for r in raw if r[2]==k]);m,q=np.nanquantile(x,[.5,.9],axis=0);ok=np.flatnonzero(np.maximum.accumulate(q[::-1])[::-1]<=2)
 stats.append([name,len(x),int(sum(~np.isfinite(x[:,0]))),int(ok[0]) if ok.size else None]);curves.extend([[name,t,t+1,m[t],q[t]] for t in range(60)])
write('curves.csv',['method','start_s','end_s','median','p90'],curves);write('settling.csv',['method','resets','undefined','start_s'],stats)
write('associations.csv',['case','R1','R2','Rfixed','abslog_retest','abslog_fixed','retest_NMSE','fixed_NMSE','fixed_ratio'],B)
x=np.array([r[1:] for r in B]);q=np.quantile(x[:,-1],[.1,.25,.5,.75,.9])
s={'A':stats,'B_quantiles':q.tolist(),'B_spearman_retest':spearmanr(x[:,3],x[:,5]).statistic,'B_spearman_fixed':spearmanr(x[:,4],x[:,6]).statistic,'R1_range':[x[:,0].min(),x[:,0].max()],'fixed_predictor_unique':len(np.unique(x[:,4])),'fixed_predictor_range':[min(x[:,4]),max(x[:,4])],'n':len(x)}
(dest/'AB.json').write_text(json.dumps(s,indent=2));print(s)
