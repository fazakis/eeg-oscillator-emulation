"""Read the distributed observations; write typeset table rows to outputs/."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'calibration/results'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
METHODS = ['Fixed', 'Ridge', 'Forest', 'GP', 'TCN', 'LSTM', 'CNN', 'Proxy']

def read(file):
    with (DATA / file).open() as stream:
        return list(csv.DictReader(stream))

def fmt(number):
    return f'{float(number):.3g}'

def sci(number, digits=3):
    mantissa, exponent = f'{number:.{digits-1}e}'.split('e')
    return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'

def table(name, rows):
    lines = [' & '.join(map(str,row))+r' \\' for row in rows]
    (OUT / (name+'.tex')).write_text('\n'.join(lines)+'\n')

def select(rows, **criteria):
    return [row for row in rows if all(row[k]==v for k,v in criteria.items())]
