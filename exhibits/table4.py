from common import read,table,np,select,fmt
data=read('timing/timings.csv')
rows=[]
for method in dict.fromkeys(r['operation'] for r in data):
    t=[float(r['seconds']) for r in select(data,operation=method)]
    label={'Calibration':'Bounded calibration','Forest':'Random forest'}.get(method,method)
    rows.append([label,fmt(np.median(t)),fmt(min(t))+'--'+fmt(max(t))])
table('table4',rows)
