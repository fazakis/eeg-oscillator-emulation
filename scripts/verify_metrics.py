"""Recombine channel errors and reproduce the manuscript's paired comparisons."""
from collections import defaultdict, Counter
import csv, random, statistics
from pathlib import Path
from math import isclose
root=Path(__file__).resolve().parents[1]/'results'
for domain in ('synthetic','schalk'):
    synth=domain=='synthetic'
    def key(r):
        return r.get('test_seed',r.get('subject')),r['model'],r.get('target',r.get('output'))
    grouped=defaultdict(lambda:[0.,0.])
    with (root/f'{domain}-channels.csv').open() as f:
        for row in csv.DictReader(f):
            acc=grouped[key(row)]
            acc[0]+=float(row.get('sum_squared_errors',row.get('squared_error_sum')))
            acc[1]+=float(row.get('ekf_centered_sum_squares',row.get('centered_ekf_sum_squares')))
    scores={}
    with (root/f'{domain}.csv').open() as f:
        for row in csv.DictReader(f):
            k=key(row); err,var=grouped[k]; score=float(row['nmse'])
            assert isclose(err/var,score,rel_tol=1e-12), k
            scores[k]=score
    assert len(scores)==len(grouped)==(1200 if synth else 1308)
    print(domain,len(scores),'aggregate scores verified')
    gp,forest=('Approx. GP','Random forest') if synth else ('GP','Forest')
    ids=sorted({k[0] for k in scores},key=int)
    for target,pair in [('Frequency',(forest,gp)),('Amplitude',(gp,'Ridge'))]:
        ratios=[scores[(i,pair[0],target)]/scores[(i,pair[1],target)] for i in ids]
        rng=random.Random(3953)
        bootstrap=sorted(statistics.median(rng.choices(ratios,k=len(ids))) for _ in range(10000))
        print(target,pair,'wins',sum(v<1 for v in ratios),'paired median ratio',
              statistics.median(ratios),'bootstrap interval',bootstrap[249],bootstrap[9749])
