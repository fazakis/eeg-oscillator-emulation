"""Recompute the complete first S3b recording including calibration."""
import sys
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'simulation'))
from sweep import prepare
from simulation import CACHE
prepare(0)
with (root/'results/s3b-all-seeds.csv').open() as f:
    reference=next(csv.DictReader(f))
actual=np.load(CACHE/'rep-0.npz')['corr'].ravel()
expected=np.array([float(reference[name]) for name in ('EKF_freq_r','EKF_mag_r','HT_freq_r','HT_mag_r')])
print('Expected:',expected,'Recomputed:',actual)
np.testing.assert_allclose(actual,expected,rtol=0,atol=5e-10)
