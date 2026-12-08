from common import read,table,select,fmt
mixed={r['case']:r for r in read('absolute/direct-uncapped.csv')}
rows=[]
for r in select(read('matched-reuse/matched-scores.csv'),output='frequency'):
    m=mixed[r['case']]
    rows.append([r['case'],*[fmt(r[k]) for k in ['retest_NMSE','NMSE','ratio']],fmt(m['fixed_NMSE']),fmt(m['paired_ratio'])])
table('s6b',rows)
