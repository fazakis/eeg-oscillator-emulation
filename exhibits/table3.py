from common import METHODS,read,table,np,select,fmt,sci
data=read('new-analysis/window-check.csv')
rows=[]
for method in METHODS:
    row=[method]
    for output in ('frequency','amplitude'):
        for period in ('full','first5','post5'):
            value=np.median([float(r[output]) for r in select(data,method=method,period=period)])
            if (method,output,period)==('Fixed','amplitude','post5'):
                row.append('SP')
            else:
                row.append(sci(value) if value<1e-4 else fmt(value))
    rows.append(row)
table('table3',rows)
