from archive import *
import csv,collections,sys
def main():
 rows=[]
 for id in ids:
  raw=np.load(f'bins/{id}-Precision.npz');s=raw['sse'];den32=np.load(f'bins/{id}-den.npz')['matched']
  grp='Schalk' if id.startswith('S') else 'Synthetic'
  for k,key in enumerate(('archived_float32','replayed_double')):
   den=den32 if k==0 else raw['den_double']
   for o,out in enumerate(('frequency','amplitude')):
    ratio=s[k,0,o]/s[k,1,o] if s[k,1,o] else np.inf if s[k,0,o] else np.nan
    rows.append([grp,id,key,out,s[k,0,o]/den[o],s[k,1,o]/den[o],s[k,2,o]/den[o],ratio,int(s[k,0,o]<=s[k,1,o])])
 with open('results/precision.csv','w') as f:w=csv.writer(f);w.writerow(['group','case','reference_precision','output','fixed_NMSE','retest_NMSE','quantization_floor_NMSE','paired_ratio','within']);w.writerows(rows)
 text=[]
 for grp in ('Schalk','Synthetic'):
  for key in ('archived_float32','replayed_double'):
   for out in ('frequency','amplitude'):
    aa=[r for r in rows if r[0]==grp and r[2:4]==[key,out]]
    text.append([grp,key,out,*np.nanmedian(np.array([r[4:8] for r in aa]),axis=0),sum(r[-1] for r in aa),len(aa)])
 from report import table
 Path('results/precision.txt').write_text('Numerical precision check: fixed model and retest are compared to exactly the same reference precision on the same samples. Floor = replayed double reference vs archived float32, zero by construction in fully double comparison. Ratios are per-case before taking medians.\n\n'+table(['group','reference','output','fixed NMSE','retest NMSE','floor NMSE','median x','within','N'],text)+'\n\n'+Path('precision-note.txt').read_text())
if __name__=='__main__':main()
