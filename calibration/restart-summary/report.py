import csv,math
from collections import Counter
from pathlib import Path
import numpy as np
ret=Path('../retest-proxies'); base=Path('../all-startup'); ar=base/'results'
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def keyed(rows,*keys):return {tuple(r[k] for k in keys):r for r in rows}
med=np.median
ids=[f'S{i:03}' for i in range(1,110)]
sub=[id for i,id in enumerate(ids) if i%12!=0];assert len(sub)==99
methods=['Fixed','Capped retest','Uncapped retest'];outs=['frequency','amplitude']
ts=read(ret/'times.csv'); lines=[]
def show(s): lines.append(str(s))
def km(rows,key):
 events=Counter(int(r[key]) for r in rows if r[key]);cens=Counter(int(r['length_seconds']) for r in rows if not r[key])
 left=len(rows);surv=1;qs=[]
 for t in sorted(events.keys()|cens.keys()):
  surv*=1-events[t]/left
  while len(qs)<3 and 1-surv+1e-14>=[.75,.9,.95][len(qs)]:qs.append(t)
  left-=events[t]+cens[t]
 assert left==0 and len(qs)==3
 return qs
def group(m,o):return [r for r in ts if r['method']==m and r['output']==o]
qmax=0
for m in methods:
 for o in outs:
  a=group(m,o);assert len(a)==1199
  q=[km(a,key) for key in ['first_bin_end','five_consecutive_end']]
  show(f'{m}, {o}: {q[0]} first; {q[1]} five consecutive; censored {sum(not r["first_bin_end"] for r in a)}/{sum(not r["five_consecutive_end"] for r in a)}')
  if o=='frequency':qmax=max(qmax,q[1][-1])
for m in methods:
 for o in outs:
  n=sum(0<int(r['five_consecutive_end'] or 99999)<=qmax for r in group(m,o))
  show(f'{m} {o}: {n}/1199 had five consecutive passing seconds by {qmax}s.')
sc=keyed(read(ar/'scores.csv'),'case','model','output','scope')
pa=keyed(read(ar/'common-precision-pairs.csv'),'case','model','output')
pr=keyed(read(ret/'scores.csv'),'participant','method','output','scope')
data=[]
show('\n99 participants. Capped retest levels, with common archived reference:')
for o in outs:
 a=[pr[i,'Capped retest',o,'post5'] for i in sub]
 show(f'{o} retest {med([float(r["Eq6_NMSE"]) for r in a]):.10g}, {sum(r["interpretation"].startswith("indist") for r in a)}/99 indistinguishable at storage precision.')
for model in ['Fixed','Forest','GP','Proxy','Proxy vs uncapped']:
 for o in outs:
  a=[]
  for i in sub:
   if model=='Proxy vs uncapped':
    r=pr[i,model,o,'post5'];nm=float(r['Eq6_NMSE']);rm=float(r['RMSE_Hz_or_uV']);floor=float(r['rounding_floor_NMSE']);level=None;within=None;rr=None
   else:
    r=pa[i,model,o];nm=float(r['matched_NMSE']);level=float(r['matched_retest_NMSE']);within=int(r['within']);rr=float(r['times_retest']);rm=float(sc[i,model,o,'matched']['RMSE_Hz_or_uV_or_AU'])
    floor=float(pr[i,'Fixed',o,'post5']['rounding_floor_NMSE'])
   limited=nm<=2*floor;unresolved=level is not None and level<=2*floor
   tag='indistinguishable at storage precision'
   data.append([i,model,o,nm,rm,level,within,tag if limited or unresolved else rr,tag if limited else 'above floor',tag if unresolved else ('above floor' if level is not None else '')])
   a.append((nm,rm,level,within,rr,limited,unresolved))
  n,r,l,w,rat,f,uf=zip(*a)
  show(f'{model} {o}: NMSE {med(n):.10g}; RMSE {med(r):.9g}; {sum(f)} at floor; within {sum(w) if l[0] is not None else "n/a"}; paired ratio {("indistinguishable at storage precision (score or retest level)" if sum(f)>49 or sum(uf)>49 else f"{med(rat):.7g}") if l[0] is not None else "n/a"}.')
show('\nUncapped fits. Participant-median steady-state gains.')
first=keyed([r for r in read(ret/'gains.csv') if r['fit']=='uncapped' and r['scope_after_5s']=='R04-R14'],'participant')
win=keyed(read(ar/'uncapped-winners.csv'),'case','period')
pp=[]
for m in ('first','second'):
 for i in ids:
  r=win[i,m];ratio=float(r['Q'])/float(r['R']);assert np.isclose(ratio,float(r['ratio']),rtol=1e-13)
  gap=float(first[i,]['median_1_minus_K1']) if m=='first' else float(Path(f'rows/{i}.txt').read_text())
  pp.append((i,m,ratio,1-gap,gap))
for m in ('first','second','pooled'):
 a=np.array([v[2:] for v in pp if v[1]==m or m=='pooled']);q,k,g=a.T
 show(f'{m} Q/R min {q.min():.7g} median {med(q):.7g} max {q.max():.7g}; above 1e5 {sum(q>1e5)}/{len(q)}. K1 min {k.min():.16g} median {med(k):.16g} max {k.max():.16g}; 1-K1 min {g.min():.7g} median {med(g):.7g} max {g.max():.7g}.')
for file,rows in [('heldout.csv',[['id','method','output','NMSE','RMSE_Hz_or_uV','capped_retest_NMSE','within','paired_ratio_or_storage_note','score_precision','retest_precision'],*data]),('gains.csv',[['id','minute','Q_over_R','participant_median_K1','participant_median_R_over_S'],*pp])]:
 with open(file,'w') as f:csv.writer(f).writerows(rows)
Path('summary.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
