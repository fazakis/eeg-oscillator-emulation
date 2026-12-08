from report import *
def main():
 rows=[];pa=[]
 for id in ids:
  grp='Schalk' if id[0]=='S' else 'Synthetic'
  d=np.load(f'bins/{id}-den.npz');lens=d['lens']//120
  run=np.repeat(np.arange(len(lens)),lens);time=np.concatenate([np.arange(n) for n in lens]);m=(run>0)&(time>=5) if grp=='Schalk' else time>=120
  ret=np.load(f'bins/{id}-Precision.npz')['sse'][0,1,:]
  samples=120*(64 if grp=='Schalk' else 38);level=ret/d['Nmatched']
  for model in models:
   e=np.load(f'bins/{id}-{model}.npz')['sse']
   for o,output in enumerate(outs):
    se=float(e[o,m].sum())
    pa.append([grp,id,model,output,se/d['matched'][o],ret[o]/d['matched'][o],ratio(se,ret[o]),int(se<=ret[o])])
    for j,L in enumerate(lens):
     t,f=cross(e[o,run==j]/samples,level[o]);rows.append([grp,id,j+3 if grp=='Schalk' else 1,model,output,L,t or None,f or None])
 csvout('common-precision-times.csv',['group','case','run','model','output','observed_s','first_end_s','five_consecutive_end_s'],rows)
 csvout('common-precision-pairs.csv',['group','case','model','output','matched_NMSE','matched_retest_NMSE','times_retest','within'],pa)
 ss=[]
 for grp in ('Schalk','Synthetic'):
  for model in models:
   for o in outs:
    a=[r for r in rows if r[0]==grp and r[3:5]==[model,o]]
    p=[r for r in pa if r[0]==grp and r[2:4]==[model,o]]
    b=[r[-2] for r in a if r[-2]];v=[r[-1] for r in a if r[-1]]
    ss.append([grp,model,o,len(p),median([r[4] for r in p]),median([r[5] for r in p]),median([r[6] for r in p]),sum(r[7] for r in p),len(a),len(b),median(b),len(v),median(v)])
 Path('results/common-precision.txt').write_text('Verification using one common archived float32 reference for BOTH estimator and second-minute retest. These NMSE ratios and attainment counts remove the asymmetry between stored teacher precision and the double retest calculation. Time in seconds, conditional on attaining, censored otherwise. Synthetic ratios close to the numerical precision floor should not be interpreted literally.\n\n'+table(['group','model','output','N','model NMSE','retest NMSE','paired x','within','resets','ever','1st s','sustained','5th s'],ss))
if __name__=='__main__':main()
