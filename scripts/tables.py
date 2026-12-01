from pathlib import Path
import csv
import math
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
def fmt(value):
    if 0 < value < .0001:
        exponent = math.floor(math.log10(value))
        return '$%.3g\\,10^{%d}$' % (value/10**exponent, exponent)
    return '%.3g' % value

def table(dataset):
    with (ROOT/'results'/f'{dataset}.csv').open() as f:
        rows=list(csv.DictReader(f))
    aliases={'GP':'Approx. GP','Forest':'Random forest'}
    lines=[]
    for model in ['Approx. GP','Random forest','Ridge','LSTM','TCN','CNN']:
        cells=[model]
        for output in ['Frequency','Amplitude']:
            group=[r for r in rows if aliases.get(r['model'],r['model'])==model and r.get('target',r.get('output'))==output]
            assert len(group)==(100 if dataset=='synthetic' else 109)
            values=[float(r['nmse']) for r in group]
            q=st.quantiles(values,n=4,method='inclusive')
            rmse=st.median(float(r.get('rmse',r.get('rmse_hz_or_microvolts'))) for r in group)
            cells.extend((fmt(st.median(values)), fmt(q[0])+'--'+fmt(q[2]),fmt(rmse)))
        lines.append(' & '.join(cells)+r' \\')
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    (out/f'{dataset}-table.tex').write_text('\n'.join(lines)+'\n')
