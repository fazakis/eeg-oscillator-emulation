from pathlib import Path
import numpy as np
from collections import Counter
import csv,html,io,base64,json
p=Path('results')
ids=sorted(q.stem for q in Path('inputs').glob('*.mat'))
ids=sorted(ids,key=lambda x:(not x.startswith('S'),x))
assert len(ids)==15
def table(headers,rows):
    def val(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    tag=lambda a:'<tr>'+''.join('<td>'+html.escape(val(x))+'</td>' for x in a)+'</tr>'
    return '<table><thead>'+tag(headers)+'</thead><tbody>'+''.join(map(tag,rows))+'</tbody></table>'
def csvfile(name,headers,rows):
    with open(name,'w') as f:w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def download(name):
    uri=base64.b64encode(Path(name).read_bytes()).decode()
    return f'<a download="{name}" href="data:text/csv;base64,{uri}">{name}</a>'
gridrows=[]; fitrows=[]; gs=[]; cross=[]; fs=[]; statuses=Counter();parity=[];checkBest=[];bestRat=[]; term=[];badeval=0
for id in ids:
    a=np.loadtxt(p/f'grid_{id}.csv',delimiter=','); assert a.shape==(165,4) and not a[:,3].any()
    gridrows.extend([id,*row] for row in a)
    v=a[:,2].reshape(5,33); b=v[2]; k=np.argmin(b);tail=next((j/4 for j in range(32) if abs(b[j:]-b[-1]).max()<=1e-5*b[-1]),None)
    gs.append([id,k/4,b[12],b[k],b[-1],float(b[-1]-b[28]),tail])
    cross.append([id,*list(np.argmin(v,axis=1)/4),np.ptp(v[:,12]),np.ptp(v,axis=0).max()])
    for j in (1,2):
        parity.extend(abs(np.loadtxt(p/f'literal_{id}_{j}.csv')-np.loadtxt(p/f'compiled_{id}_{j}.csv')))
    fits=np.array([np.loadtxt(p/f'fit_{id}_{i}.csv',delimiter=',') for i in range(1,16)])
    assert fits.shape==(15,18)
    fitrows.extend([id,*row] for row in fits)
    best=fits[np.nanargmin(fits[:,12])]
    c=np.loadtxt(p/f'best_literal_{id}.csv',delimiter=','); assert c[0]==best[0] and c[-1]==0
    checkBest.append(abs(c[-2]-best[12]))
    bestRat.append(best[11]);term.extend(fits[:,11]);badeval+=fits[:,-1].sum()
    status=Counter(fits[:,13].astype(int));statuses.update(status)
    fs.append([id,np.nanmin(fits[:,11]),np.nanmedian(fits[:,11]),np.nanmax(fits[:,11]),int(best[0]),best[11],c[-2],','.join(f'{k}: {v}' for k,v in sorted(status.items()))])
assert max(parity)<1e-9 and max(checkBest)<1e-9
gh=['Case','R multiplier','log10 ratio','objective','nonfinite channels']
fh=['Case','start',*['start_'+s for s in ['R','Q','omega','alpha','P0']],*['end_'+s for s in ['R','Q','omega','alpha','P0']],'end_ratio','objective','sqp_info','iterations','sqp_nf','actual_objective_calls','calls_with_nonfinite_channels']
csvfile('grid.csv',gh,gridrows);csvfile('uncapped-fits.csv',fh,fitrows)
x=np.loadtxt('results/traces.csv',delimiter=',',skiprows=1)
assert x.shape==(30,7) and np.isfinite(x).all()
sums=[]
for ratio in (1e4,1e5,1e6):
    g=x[x[:,1]==ratio,3:]
    sums.append([ratio,*np.median(g,axis=0)[:2],*g[:,2:].max(axis=0),*(g<[.00798,.0000714]*2).sum(axis=0)])
sch=table(['Ratio','Median RMSE Hz','Median RMSE µV','Largest |Δ| Hz','Largest |Δ| µV','RMSE pass Hz /10','RMSE pass µV /10','Peak pass Hz /10','Peak pass µV /10'],sums)
print('SQP statuses',statuses,'terminal range',min(term),max(term),'below 1e3',sum(t<1e3 for t in term),'best range',min(bestRat),max(bestRat),'bad evals',badeval)
print('literal verification',max(parity),max(checkBest))
print(*fs,sep='\n')
