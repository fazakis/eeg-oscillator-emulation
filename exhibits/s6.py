from common import read,table,select,fmt
data=select(read('all-startup/results/common-precision-pairs.csv'),group='Schalk',output='frequency')
rows=[]
for i in range(1,110):
    case=f'S{i:03}'
    v={r['model']:r for r in select(data,case=case)}
    ret=float(v['Fixed']['matched_retest_NMSE'])
    fixed=float(v['Fixed']['matched_NMSE'])
    rows.append([case+('*' if (i-1)%12==0 else ''),fmt(ret),fmt(fixed),fmt(fixed/ret) if fixed/ret<1000 else '---',*[fmt(v[m]['matched_NMSE']) for m in ['Forest','GP','Proxy']]])
table('s6',rows)
