#!/usr/bin/env bash
# Requires the synthetic and Schalk smoke-test outputs; build seed 21000's feature data.
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=emulation/code "${SIM_PYTHON:-.venv-sim/bin/python}" -c 'from expand import build; build(0)'
bash calibration/build.sh
cd calibration/octave-audit
mkdir -p inputs results
python code/inputs.py 1 21000
for id in S001 21000; do
    export CASEID="$id"
    seq 0 15 | xargs -P "${JOBS:-4}" -I% env STARTID=% "${OCTAVE:-octave-cli}" -qf code/worker.m
    "${OCTAVE:-octave-cli}" -qf code/verify_best.m
done
python ../../tests/calibration.py
