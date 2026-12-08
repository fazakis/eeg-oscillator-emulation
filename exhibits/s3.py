from common import read,table,np,select,fmt
data=read('simulation/fold-metrics-34bda0a06d499e.csv')
rows=[]
for m in sorted(set(r['model'] for r in data)):
    row=[m]
    for target in ['Frequency','Amplitude']:
        vals=select(data,model=m,target=target)
        row.extend(fmt(np.median([float(r[k]) for r in vals])) for k in ['slope_r_vs_ekf','slope_r_vs_ground_truth'])
    rows.append(row)
table('s3',rows)
