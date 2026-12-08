from common import read,table,select
from collections import Counter
def crossing(rows,key):
    events=Counter(int(r[key]) for r in rows if r[key])
    censored=Counter(int(r['length_seconds']) for r in rows if not r[key])
    n=len(rows)
    survival=1
    quantiles=[]
    for second in sorted(events.keys()|censored.keys()):
        survival*=1-events[second]/n
        while len(quantiles)<3 and 1-survival+1e-14>=[.75,.9,.95][len(quantiles)]:
            quantiles.append(second)
        n-=events[second]+censored[second]
    return quantiles
data=read('retest-proxies/times.csv')
rows=[]
for output in ['frequency','amplitude']:
    for key,label in [('Fixed','bounded reuse'),('Capped retest','bounded retest'),('Uncapped retest','uncapped retest')]:
        v=select(data,output=output,method=key)
        rows.append([output.capitalize()+', '+label,*crossing(v,'first_bin_end'),*crossing(v,'five_consecutive_end')])
table('s1',rows)
