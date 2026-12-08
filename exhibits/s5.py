from common import read,table,np,select,fmt,METHODS
data=read('all-startup/results/scores.csv')
for g in ['Schalk','Synthetic']:
    for o in ['frequency','amplitude']:
        rows=[]
        for m in METHODS:
            d=select(data,group=g,output=o,model=m)
            vals=[fmt(np.median([float(r['NMSE']) for r in select(d,scope=s)])) for s in ['t0','early','t2','t5','t10']]
            if m=='Fixed' and o=='amplitude': vals[-2:]=['SP','SP']
            if (g,m,o)==('Synthetic','Fixed','amplitude'): vals[2]='SP'
            rows.append([m,*vals])
        table('s5-'+g+'-'+o,rows)
