from pathlib import Path
import numpy as np,csv,sys,itertools,collections
from compare import endpoint,best,windows
ids=[f'S{i:03}' for i in range(1,110,12)]+[str(i) for i in [21000,21025,21050,21075,21099]]
prev=Path('../endpoint-stability');paper=Path('../results/all-startup')
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def index(r):return int(r['trim_s'])
def val(x):return f'{x:.5g}' if isinstance(x,(float,np.floating)) else str(x)
def tab(h,rows):
 data=[[val(i) for i in row] for row in [h,*rows]]
 w=list(map(lambda c:max(map(len,c)),zip(*data)))
 return '\n'.join('  '.join(x.rjust(k) for x,k in zip(row,w)) for row in data)
def title(id):return 'Schalk' if id.startswith('S') else 'synthetic'
mods=['Fixed EKF','Forest','GP','Ridge','TCN','LSTM','CNN','Proxy']
est={};arch={}
for r in read(Path('../../results/schalk.csv')):
 id=f"S{int(r['subject']):03}";o=r['output'].lower()
 est[id,o,r['model']]=float(r['nmse']);arch[id,o]=float(r['centered_ekf_sum_squares'])
for r in read(Path('../../results/synthetic.csv')):
 est[r['test_seed'],r['target'].lower(),{'Approx. GP':'GP','Random forest':'Forest'}.get(r['model'],r['model'])]=float(r['nmse'])
for r in read(paper/'baseline-scores.csv'):
 id=f"S{int(r['unit_id']):03}" if r['domain']=='real' else r['unit_id']
 est[id,r['output'].lower(),'Fixed EKF' if r['method']=='Fixed EKF' else 'Proxy']=float(r['nmse'])
M={};nears={};rt=[];fitinfo=[]
rawfile=open('all-near-pairs.txt','w')
rawfile.write('All unordered eligible pairs. min_band_pct denotes the tightest eligible band; 0.01 pairs ALSO belong to 0.1. Eq6 NMSE columns use left and right denominators respectively. Schalk amplitude uV, synthetic amplitude AU. Peak columns refer to untrimmed traces.\n')
rw=csv.writer(rawfile);rw.writerow('case band_pct output left right trim_s startup_share_pct rmse nmse_left nmse_right peak_segment peak_channel peak_time_s peak_abs'.split())
def askey(r):return r['reference'],r['alternative']
for id in ids:
 rows=read(f'results/metrics_{id}_prior.csv')+read(f'results/metrics_{id}_new.csv')
 compare={}
 for r in rows:
  name=r['comparison'];o=r['output'];a,b=askey(r); t=index(r)
  for k in ['nmse','rmse','startup_sse_fraction','peak_abs','peak_time_s','denominator','sse']:r[k]=float(r[k])
  assert np.isfinite(r['nmse']) and np.isfinite(r['rmse'])
  if name=='near':
   g=r['near_band_pct'];compare.setdefault((g,o,a,b),{})[t]=r
  else:M.setdefault((id,name,o),{})[t]=r
 # Confirm previous figures on exactly the original score support.
 old=read(prev/f'results/pairs_minute_{id}.csv')
 for oldrow in old:
  l,b=int(oldrow['left']),int(oldrow['right'])
  for o,rm,pk in [('frequency','rmse_Hz','max_Hz'),('amplitude','rmse_amp','max_amp')]:
   row=M[id,'cap',o][0] if not l else compare['0.1',o,f'fit{l:02}',f'fit{b:02}'][0]
   assert np.allclose([row['rmse'],row['peak_abs']],[float(oldrow[rm]),float(oldrow[pk])],rtol=1e-6,atol=1e-10)
 for o,rm in [('frequency','rmse_Hz'),('amplitude','rmse_amp')]:
  assert np.isclose(M[id,'halves',o][0]['rmse'],float(read(prev/f'results/pairs_half_{id}.csv')[0][rm]),rtol=1e-6,atol=1e-10)
  if id.startswith('S'):
   assert np.isclose(arch[id,o],M[id,'cap',o][0]['denominator'],rtol=1e-6,atol=0)
   for r in read('../octave-audit/results/traces.csv'):
    if int(r['participant'])!=int(id[1:]):continue
    q='q'+str(int(float(r['ratio'])));assert np.isclose(M[id,q,o][0]['rmse'],float(r['rmse_Hz' if o=='frequency' else 'rmse_uV']),rtol=1e-6,atol=1e-10)
 for (g,o,a,b),rs in compare.items():
  if a>=b or (g=='0.1' and ('0.01',o,a,b) in compare):continue
  for t,r in rs.items():rw.writerow([id,g,o,a,b,t,*[f'{x:.9g}' for x in [100*r['startup_sse_fraction'],r['rmse'],r['nmse'],compare[g,o,b,a][t]['nmse']]],r['peak_segment'],r['peak_channel'],r['peak_time_s'],val(r['peak_abs'])])
 for g in ['0.01','0.1']:
  for o in ['frequency','amplitude']:
   sets=[v for (band,output,a,b),v in compare.items() if band==g and output==o]
   if sets:
    for label,metric in [('near','nmse'),('peak','peak_abs')]:
     M[id,label+g,o]=max(sets,key=lambda v:v[0][metric])
 for period in (['task','rest'] if id.startswith('S') else ['task']):
  a=endpoint(id,period);w=best(a)
  literal=np.loadtxt(f'checks/ok_{id}_{period}.csv',delimiter=',')
  assert np.isclose(w[12],literal[0],rtol=0,atol=1e-9)
  fitinfo.append([id,period,int(w[0]),w[11],w[12],int(w[13]),sum(a[:,13]==101),sum(a[:,13]==104)])
rawfile.close()
out=['Equal-length calibration retest | per-participant results',
'NMSE first: squared difference summed across all scored channel-samples, divided by the summed within-channel variance numerator (centered sum of squares) of the stated reference. For trimmed NMSE the channel means are recomputed. Physical RMSE is provided as context; no amplitude pass/fail.',
'R03 second minute (task) and R01 first minute (eyes-open rest) were calibrated separately with the saved ICA and gain. Both are compared with the uncapped R03 first-minute winner, scoring R04–R14 only. The historical estimator values alongside them are exactly the paper scores: those use the capped teacher and include the remaining R03 segment. Same Eq. 6, NOT the same denominator or support, and not a reranking. Schalk paper cohort medians: fixed EKF frequency 0.0333; forest frequency 0.0962; GP amplitude 0.0000340. Proxy = lag frequency or sample-pair norm amplitude.']
for ids1 in (ids[:10],ids[10:]):
 for o in ['frequency','amplitude']:
  vals=[]
  for id in ids1:
   v=M[id,'task',o][0]
   vals.append([id,v['nmse'],M[id,'rest',o][0]['nmse'] if (id,'rest',o) in M else 'N/A',*[est[id,o,k] for k in mods]])
  out += [title(id)+' '+o+' | per-case retest NMSE next to published estimator NMSE',tab(['case','task retest','rest retest',*mods],vals)]
out+=['Synthetic: minute 2 vs minute 1 evaluated on minutes 3–20 after one reset at minute 3. No synthetic R01, rest or task-run analogue; historical synthetic estimator scores include all 20 minutes. Amplitude AU is not convertible to microvolts.']
names=['task','rest','cap','near0.01','near0.1','peak0.01','peak0.1','halves','q10000','q100000','q1000000']
def row(v):
 r=v[0];return [r['nmse'],r['rmse'],*[100*v[t]['startup_sse_fraction'] for t in (2,5,10)],*[v[t]['rmse'] for t in (2,5,10)],*[v[t]['nmse'] for t in (2,5,10)],r['peak_abs'],r['peak_segment'],r['peak_channel'],r['peak_time_s']]
summ=[]
for grp,subset in [('Schalk',ids[:10]),('synthetic',ids[10:])]:
 for name in names:
  for o in ['frequency','amplitude']:
   vals=[M[id,name,o] for id in subset if (id,name,o) in M]
   if not vals:continue
   med=lambda gen:np.median(list(gen))
   summ.append([grp,name,o,len(vals),med(v[0]['nmse'] for v in vals),med(v[5]['nmse'] for v in vals),*[med(100*v[t]['startup_sse_fraction'] for v in vals) for t in [2,5,10]],med(v[0]['rmse'] for v in vals),med(v[5]['rmse'] for v in vals),sum(v[0]['peak_time_s']<5 for v in vals)])
hdr=['cohort','contrast','output','N','NMSE full','NMSE -5s','%SSE 2s','%SSE 5s','%SSE 10s','RMSE full','RMSE -5s','peak<5s N']
out+=['Across-case medians, NOT pooled ratios. -5s means discard the first five seconds after every reset without restarting. Fractions describe squared difference, not time or proportion of peaks.',tab(hdr,summ)]
out+=['Individual reset diagnostics. near0.01 / near0.1 selects largest FULL-data NMSE across both orientations; the same pair is followed through trimming. peak0.01 / peak0.1 separately follows the pair with the largest single-sample absolute difference. S049 had one eligible endpoint at 0.01% (no pair). All underlying eligible pairs are in the companion data. cap, near, half, ratio-only retain the historical score support. The peak columns locate the full-data maximum, run number (real), electrode and seconds since reset. Units are Hz or µV on real data; Hz or AU on synthetic data.']
for name in names:
 rows=[]
 for id in ids:
  for o in ['frequency','amplitude']:
   if (id,name,o) not in M:continue
   v=M[id,name,o];r=v[0]
   rows.append([id,o,r['reference']+'/'+r['alternative'],*row(v)])
 out += [name,tab(['case','output','ref/other','NMSE0','RMSE0','%SSE2','%SSE5','%SSE10','RMSE-2','RMSE-5','RMSE-10','NMSE-2','NMSE-5','NMSE-10','absPeak','run','ch','sec'],rows)]
out+=['New uncapped fits: winning start and terminal ratio/cost; all new winning costs verified against interpreted GA_EKFOT on the entire minute, and all new winning trace spot checks passed. Codes 101 normal, 104 step too small.',tab(['case','period','start','Q/R','J','status','n101','n104'],fitinfo),'Frozen protocol',Path('protocol.txt').read_text()]
Path('equal-minute-results.txt').write_text('\n\n'.join(out))
print(tab(hdr,[r for r in summ if r[1] in ('task','rest','cap','near0.01','near0.1')]))
for o in ('frequency','amplitude'):
 for name in ('cap','near0.01','near0.1','task','rest'):
  vals=[(M[id,name,o][0]['peak_abs'],id,M[id,name,o][0]['peak_time_s']) for id in ids[:10] if (id,name,o) in M];print(o,name,'largest peak',max(vals))
