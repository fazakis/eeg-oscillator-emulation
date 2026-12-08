from common import read,table,select,fmt
data=read('restart-summary/gains.csv')
rows=[]
for case in sorted(set(r['id'] for r in data)):
    v={r['minute']:r for r in select(data,id=case)}
    rows.append([case,*[fmt(v[m][k]) for m in ['first','second'] for k in ['Q_over_R','participant_median_R_over_S']]])
table('s7',rows)
