from common import read, table, np, select, sci
rows=[]
for group, label in [('Fixed','Bounded reuse vs. bounded'),('Bounded retest','Bounded retest'),('Uncapped retest','Uncapped retest'),('Matched','Uncapped reuse vs. uncapped'),('Mixed','Bounded reuse vs. uncapped')]:
    source='matched-reuse' if group in ('Matched','Mixed') else 'absolute'
    data=read(source+'/late-runs.csv')
    row=[label]
    for start in ('30','60'):
        v=select(data,method=group,from_s=start)
        errors=[float(r.get('RMSE_Hz',r.get('RMSE'))) for r in v]
        row.extend(sci(q) for q in np.quantile(errors,[.5,.9]))
        row.append(sum(r['at_floor'] in ('True','1') for r in v))
    rows.append(row)
table('table2',rows)
