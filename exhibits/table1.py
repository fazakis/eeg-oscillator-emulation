from common import read, table, np, select
base = read('absolute/threshold-runs.csv')
matched = read('matched-reuse/threshold-runs.csv')
rows = []
for tolerance in ['0.1','0.05','0.02','0.01','0.005']:
    row = [tolerance]
    for group in ['Fixed','Bounded retest','Uncapped retest','Matched']:
        if group == 'Matched':
            events = [int(r['start_or_61']) for r in select(matched,tolerance=tolerance)]
        else:
            events = [int(r['discard_s_61_is_not_reached']) for r in select(base,method=group,tolerance_Hz=tolerance)]
        assert len(events)==1198
        row.extend(np.quantile(events,[.5,.9,.95],method='inverted_cdf'))
    rows.append(row)
table('table1',rows)
