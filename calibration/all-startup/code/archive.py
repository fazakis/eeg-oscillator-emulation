from base import *
import csv
def archived():
 out={}
 def read(p):
  with p.open() as f:return list(csv.DictReader(f))
 for r in read(Path('../../results/schalk.csv')):
  out[f"S{int(r['subject']):03}",r['model'],r['output'].lower()]=float(r['nmse'])
 for r in read(Path('../../results/synthetic.csv')):
  name={'Approx. GP':'GP','Random forest':'Forest'}.get(r['model'],r['model'])
  out[r['test_seed'],name,r['target'].lower()]=float(r['nmse'])
 for r in read(Path('../results/all-startup/baseline-scores.csv')):
  id=f"S{int(r['unit_id']):03}" if r['domain']=='real' else r['unit_id']
  out[id,'Fixed' if r['method']=='Fixed EKF' else 'Proxy',r['output'].lower()]=float(r['nmse'])
 return out
if __name__=='__main__':
 vals=archived();bad=[];n=0;worst=(0,None)
 for p in Path('bins').glob('*.npz'):
  id,name=p.stem.split('-');den=Path('bins')/f'{id}-den.npz'
  if name not in ['Forest','Ridge','GP','TCN','LSTM','CNN','Fixed','Proxy'] or not den.exists():continue
  a=np.load(p)['sse'].sum(1)/np.load(den)['t0']
  for o,v in zip(['frequency','amplitude'],a):
   target=vals[id,name,o];n+=1
   pair=(abs(v-target)/target,[id,name,o,v,target])
   if pair[0]>worst[0]:worst=pair
   if not np.isclose(v,target,rtol=1e-4,atol=1e-12):bad.append(pair)
 print(n,'checked;',len(bad),'mismatches. Largest relative difference:',worst)
 print(bad[:5])
