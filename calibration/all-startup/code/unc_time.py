"""Sensitivity: identical attainment rule applied to the uncapped/uncapped retest MSE."""
from report import *
import collections
def main():
 rows=[];ratios=[]
 for id in ids[:109]:
  d=np.load(f'bins/{id}-den.npz');lens=d['lens']//120
  run=np.repeat(np.arange(len(lens)),lens);time=np.concatenate([np.arange(n) for n in lens]);m=(run>0)&(time>=5)
  u=np.load(f'bins/{id}-UncappedRetest.npz')['sse'][:,m].sum(1)
  samples=120*64;level=u/d['Nmatched']
  pre=np.load(f'bins/{id}-Precision.npz')['sse']
  for o,output in enumerate(outs):
   ratios.append([id,output,ratio(pre[1,0,o],u[o]),int(pre[1,0,o]<=u[o])])
   for model in models:
    e=np.load(f'bins/{id}-{model}.npz')['sse']
    for j,L in enumerate(lens):
     t,f=cross(e[o,run==j]/samples,level[o])
     rows.append([id,j+3,model,output,L,t or None,f or None])
 csvout('uncapped-reset-times.csv',['case','run','model','output','observed_s','first_end_s','five_consecutive_end_s'],rows)
 summary=[]
 for n in models:
  for o in outs:
   a=[r for r in rows if r[2:4]==[n,o]];v=[r[-2] for r in a if r[-2]];w=[r[-1] for r in a if r[-1]]
   summary.append([n,o,len(a),len(v),median(v),len(w),median(w)])
 Path('results/uncapped-time.txt').write_text('Secondary comparison: uncapped-first vs uncapped-second task minute, same independent scoring support and same 1-s / 5-consecutive rules. Conditional times among reaching resets only. Models still predict the paper\'s capped reference.\n\n'+table(['model','output','N resets','ever','1st end s','5 consecutive','5th end s'],summary)+'\n\nFixed/capped in double vs uncapped retest MSE: '+str([(o,median([r[2] for r in ratios if r[1]==o]),sum(r[3] for r in ratios if r[1]==o)) for o in outs])+' (output, median paired ratio, # within / 109).')
if __name__=='__main__':main()
