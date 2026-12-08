from run import prior,paths,Path,np
import csv
from collections import defaultdict
def write(name,rows):
 with open(name,'w') as f:
  w=csv.writer(f);w.writerows(rows)
def firsts(x,lvl):
 good=x<=lvl
 h=np.flatnonzero(good);v=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,dtype=int),'valid')==5)
 return (int(h[0]+1) if h.size else '',int(v[0]+5) if v.size else '')
def m(a):
 return np.median(a) if len(a) else float('nan')
scores=[];times=[];gains=[];agg=defaultdict(list);hits=defaultdict(list)
phase=['first5','post5','post5 including R03'];outputs=['frequency','amplitude']
for i in range(1,110):
 id=f'S{i:03}';r=np.load(f'rows/{id}.npz');_,x,y,meta,lens=paths(id)
 load=lambda name:np.load(prior/f'bins/{id}-{name}.npz')
 unc=load('UncappedRetest')['sse'];ret64=load('CappedRetest')['sse'];fixed=load('Fixed')['sse'];s=r['se']
 L=np.array(lens)//120;t=np.concatenate([np.arange(v) for v in L]);j=np.repeat(np.arange(len(L)),L)
 masks=[(j>0)&(t<5),(j>0)&(t>=5),t>=5]
 for name,e,k,yard,h in [('Fixed',fixed,0,s[0],0),('Capped retest',s[0],0,s[0],0),('Capped retest double',ret64,2,ret64,0),('Uncapped retest',unc,1,unc,1),('Uncapped second vs capped first',s[1],0,s[0],0),('Proxy vs uncapped',s[2],1,None,1),('Proxy vs capped',load('Proxy')['sse'],0,None,0)]:
  for w,mask in enumerate(masks):
   ss=e[:,mask].sum(1);den=r['den'][k,w];n=r['N'][w];floor=r['floor'][h,w]
   for o,output in enumerate(outputs):
    rm=np.sqrt(ss[o]/n)/(meta['gain'] if o else 1);nm=ss[o]/den[o];fl=floor[o]/den[o];limited=ss[o]<=2*floor[o]
    status='indistinguishable at storage precision' if limited else 'above storage floor'
    scores.append([id,name,output,phase[w],nm,rm,fl,status]);agg[name,output,w].append((nm,rm,fl,limited))
  if yard is not None:
   level=yard[:,masks[1]].sum(1)/r['N'][1]
   for run in range(1,len(L)):
    for o,output in enumerate(outputs):
     f,g=firsts(e[o,j==run]/(120*len(x)),level[o]);times.append([id,name,output,run+3,L[run],f,g])
     hits[name,output].append((f,g))
 for k,method in enumerate(['capped','uncapped']):
  for w,scope in enumerate(['R04-R14','R03 remainder + R04-R14']):
   gap=r['medgap'][k,w];gains.append([id,method,scope,1-gap,gap])
write('scores.csv',[['participant','method','output','scope','Eq6_NMSE','RMSE_Hz_or_uV','rounding_floor_NMSE','interpretation'],*scores])
write('times.csv',[['participant','method','output','run','length_seconds','first_bin_end','five_consecutive_end'],*times])
write('gains.csv',[['participant','fit','scope_after_5s','median_K1','median_1_minus_K1'],*gains])
out=['ALL 109 SCHALK PARTICIPANTS | R04–R14 unless explicitly noted. All NMSE and RMSE summaries are participant medians. Startup Eq.6 is centered within channel over first-5-s samples only. Threshold crossings are pooled over 1,199 resets; times are conditional medians among crossing runs, not permanent settling times. Numbers below the measured resolution are given for reproducibility, not as evidence of detectable error.\n']
for (name,output,w),rows in agg.items():
 a=np.array(rows);nm,rm,fl,_=np.median(a,axis=0);n=int(a[:,3].sum())
 out.append(f'{name:30} {output:10} {phase[w]:22} NMSE {nm:.9g} RMSE {rm:.8g} floor NMSE {fl:.6g}; {n}/109 indistinguishable at storage precision')
out.append('\nAttainment of own post5 retest MSE (fixed and mixed-procedure use capped retest):')
for (name,output),a in hits.items():
 f=[t for t,g in a if t];v=[g for t,g in a if g]
 out.append(f'{name:30} {output:10} first: {len(f)}/{len(a)} at {m(f):g}s; five consecutive: {len(v)}/{len(a)} at {m(v):g}s.')
out.append('\nMedian first-state waveform gain: participant medians first, then cohort median.')
for k in ('capped','uncapped'):
 for scope in ('R04-R14','R03 remainder + R04-R14'):
  x=[r[-1] for r in gains if r[1:3]==[k,scope]];q=m(x)
  out.append(f'{k} {scope} K1={1-q:.16g}; median complement R/S={q:.10g}; participant complement range [{min(x):.6g}, {max(x):.6g}].')
Path('summary.txt').write_text('\n'.join(out)+'\n')
