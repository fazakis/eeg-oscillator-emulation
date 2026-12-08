"""Aggregate exact within-second SSE on frozen scoring supports (separate outputs)."""
from archive import archived
from base import *
from collections import Counter,defaultdict
import csv,math
models=['Fixed','Ridge','Forest','GP','TCN','LSTM','CNN','Proxy']; outs=['frequency','amplitude']
archive=archived()
def pretty(x):
 if x is None:return '—'
 if isinstance(x,(float,np.floating)):return '—' if np.isnan(x) else f'{x:.5g}'
 return str(x)
def table(header,rows):
 data=[[pretty(v) for v in r] for r in [header,*rows]];w=[max(map(len,c)) for c in zip(*data)]
 return '\n'.join('  '.join(v.rjust(s) for v,s in zip(r,w)) for r in data)
def csvout(file,h,rows):
 with open('results/'+file,'w') as f:w=csv.writer(f);w.writerow(h);w.writerows(rows)
def cross(values,ref):
 good=values<=ref;hits=np.flatnonzero(good)
 hits5=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,dtype=int),mode='valid')==5)
 return (int(hits[0]+1) if hits.size else 0,int(hits5[0]+5) if hits5.size else 0)
def ratio(a,b):return a/b if b else (np.inf if a else np.nan)
def run():
 scores=[];times=[];paired=[];refrow=[];fullcheck=[];fits=[];N={}
 for id in ids:
  real=id.startswith('S');group='Schalk' if real else 'Synthetic'
  i,x,y,meta,lens=paths(id);gain=meta.get('gain',1);ch=x.shape[0]
  dd=np.load(f'bins/{id}-den.npz');lens=np.array(lens);assert np.array_equal(dd['lens'],lens)
  ts=np.concatenate([np.arange(n//120) for n in lens]);run=np.repeat(np.arange(len(lens)),lens//120)
  mat=run>0 if real else ts>=120
  masks={**{f't{t}':ts>=t for t in (0,2,5,10)},'early':ts<5,'matched':mat&(ts>=5),'matched0':mat}
  ret=np.load(f'bins/{id}-CappedRetest.npz')['sse']
  unc=np.load(f'bins/{id}-UncappedRetest.npz') if real else None
  if real:
   for idx,period in enumerate(('first','second')):
    win=unc['wins'][idx]
    ok=np.loadtxt(f'checks/ok_{id}_{period}.csv',delimiter=',').ravel()
    assert abs(ok[0]-win[12])<1e-9
    fits.append([id,period,int(win[0]),win[11],win[12],int(win[13]),*win[6:11]])
  urs=unc['sse'] if real else None
  for k,mask in masks.items():
   count=int(dd['N'+k]);assert count==ch*120*sum(mask)
   for o,output in enumerate(outs):
    se=float(ret[o,mask].sum());den=float(dd[k][o]);rr=se/den
    nm_own=(urs[o,mask].sum()/unc['own_den' if k=='matched' else 'own_den0'][o]) if real and k in ('matched','matched0') else None
    refrow.append([group,id,output,k,count,rr,np.sqrt(se/count)/(1 if o==0 else gain),urs[o,mask].sum()/den if real else None,nm_own])
  for model in models:
   e=np.load(f'bins/{id}-{model}.npz')['sse']
   assert e.shape==ret.shape and np.isfinite(e).all()
   for o,output in enumerate(outs):
    for k,mask in masks.items():
     se=e[o,mask].sum();nm=se/dd[k][o];rm=np.sqrt(se/dd['N'+k])/(gain if o else 1)
     scores.append([group,id,model,output,k,float(nm),float(rm)])
     if k=='t0':
      old=archive[id,model,output]
      fullcheck.append([group,id,model,output,nm,old,abs(nm-old)/old])
      assert np.isclose(nm,old,rtol=1e-4,atol=1e-12),(id,model,output,nm,old)
     if k=='matched':
      level=ret[o,mask].sum()/dd[k][o]
      slevel=urs[o,mask].sum()/dd[k][o] if real else None
      paired.append([group,id,model,output,nm,level,ratio(nm,level),int(nm<=level),slevel,ratio(nm,slevel) if real else None,int(nm<=slevel) if real else None])
    mask=masks['matched'];threshold=ret[o,mask].sum()/dd['Nmatched']
    for j,L in enumerate(lens):
     keep=run==j;first,five=cross(e[o,keep]/(ch*120),threshold);run_id=j+3 if real else 1
     times.append([group,id,run_id,model,output,int(L//120),first or None,five or None])
 csvout('scores.csv',['group','case','model','output','scope','NMSE','RMSE_Hz_or_uV_or_AU'],scores)
 csvout('retest.csv',['group','case','output','scope','n','capped_retest_NMSE','capped_retest_RMSE','uncapped_retest_common_den_NMSE','uncapped_retest_own_den_NMSE'],refrow)
 csvout('paired.csv',['group','case','model','output','matched_model_NMSE','capped_retest_NMSE','times_capped_level','at_or_below','uncapped_retest_common_den_NMSE','times_uncapped_level','at_or_below_uncapped'],paired)
 csvout('reset-times.csv',['group','case','run','model','output','observed_seconds','first_attainment_end_s','five_consecutive_attainment_end_s'],times)
 csvout('full-verification.csv',['group','case','model','output','full_NMSE','paper_NMSE','relative_difference'],fullcheck)
 csvout('uncapped-winners.csv',['case','period','start','ratio','cost','status','R','Q','omega','alpha','P0'],fits)
 return scores,times,paired,refrow,fullcheck
def median(v):return float(np.median(v)) if len(v) else None
def summarize(result):
 scores,times,paired,refrow,fullcheck=result
 parts=['Startup and sustained agreement with the capped EEG oscillator tracker','Primary: five seconds removed after each reset. This window was chosen AFTER inspection of earlier calibration sensitivity results. See trailing frozen protocol for definitions. Below are medians across participants or synthetic recordings, not pooled across domains. Fixed=parameter-reuse EKF; Proxy column/rows means 2-second lag-product frequency or two-sample norm amplitude. Time results include failures to reach level.']
 for group in ('Schalk','Synthetic'):
  parts.append(group+' | Whole paper scoring support (real includes scored R03 remainder). Time in seconds after every reset. Synthetic fold models are out of fold.')
  for output in outs:
   rows=[];scale=[]
   for model in models:
    aa=[r for r in scores if r[0]==group and r[2:4]==[model,output]]
    def med(k,col):return median([r[col] for r in aa if r[4]==k])
    rows.append([model,*[med(k,5) for k in ('t0','t2','t5','t10','early')]])
    scale.append([model,*[med(k,6) for k in ('t0','t2','t5','t10','early')]])
   header=['model','full','trim2','trim5','trim10','first5 only']
   parts.extend([output+' Eq.6 NMSE',table(header,rows),output+' RMSE ('+('Hz' if output=='frequency' else 'µV' if group=='Schalk' else 'AU')+')',table(header,scale)])
  parts.append('After 5 s: matched comparison against the same case’s reference retest on R04–R14 only (synthetic: minutes 3–20 of uninterrupted recording). Ratio = model NMSE divided by its OWN case retest NMSE before taking the median; not ratio of medians. Last two columns use uncapped-to-uncapped retest as sensitivity check, scaled by the same capped denominator. Lower is closer. No physiological accuracy inference.')
  rr=[]
  for model in models:
   for output in outs:
    a=[r for r in paired if r[0]==group and r[2:4]==[model,output]]
    rr.append([model,output,median([r[4] for r in a]),median([r[5] for r in a]),median([r[6] for r in a]),sum(r[7] for r in a),len(a),median([r[9] for r in a]) if group=='Schalk' else None,sum(r[10] for r in a) if group=='Schalk' else None])
  parts.append(table(['model','output','model NMSE','retest NMSE','paired x','within','N','x uncapped','within unc'],rr))
  for output in outs:
   ss=[]
   for model in models:
    aa=[r for r in times if r[0]==group and r[3:5]==[model,output]]
    t1=[r[6] for r in aa if r[6] is not None];t5=[r[7] for r in aa if r[7] is not None]
    ss.append([model,len(aa),len(t1),len(aa)-len(t1),median(t1),len(t5),len(aa)-len(t5),median(t5)])
   parts.extend([output+' | Time to retest level: end of first 1-s bin at/below the capped reference’s matched steady-state MSE; also end of first five consecutive such bins. Times are conditional medians among attaining resets; nonattaining resets are censored at their individual ends, not timed as zero. Schalk: includes R03 remainder. Synthetic: a descriptive single reset of the held-out recording.',
     table(['model','resets','reached','censored','1st end s','5 consecutive','censored','5th end s'],ss)])
  yard=[]
  for output in outs:
   a=[r for r in refrow if r[0]==group and r[2:4]==[output,'matched']]
   yard.append([output,median([r[5] for r in a]),median([r[6] for r in a]),median([r[7] for r in a]) if group=='Schalk' else None,median([r[8] for r in a]) if group=='Schalk' else None])
  parts.append(table(['output','capped retest NMSE','capped RMSE','uncapped retest / capped SS','uncapped retest / own SS'],yard))
 parts += [f'Verification: {len(fullcheck)} case/method/output full-data NMSEs checked; largest relative discrepancy = {max(r[-1] for r in fullcheck):.8g}. Uncapped winners were checked against literal Octave costs. See companion files for individual reset times, participant results and raw NMSE/RMSE.',
 'Protocol frozen before runs',Path('protocol.txt').read_text()]
 Path('results/summary.txt').write_text('\n\n'.join(parts))
if __name__=='__main__':summarize(run())
