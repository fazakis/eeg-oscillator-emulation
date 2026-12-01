#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash scripts/build.sh
sim_python="${SIM_PYTHON:-.venv-sim/bin/python}"
"$sim_python" emulation/code/expand.py
python emulation/code/classical.py
python emulation/code/train_gp.py
for model in CNN TCN LSTM; do
    if [[ $model == LSTM ]]; then python emulation/code/train_lstm.py; else python emulation/code/train_wave.py "$model"; fi
    python emulation/code/score_wave.py "$model"
done
mkdir -p schalk/{ica,prepared,scores}
python schalk/code/download.py
python schalk/code/fit_ica.py
python schalk/code/prepare_real.py
python schalk/code/test_models.py cpu
python schalk/code/test_models.py gpu
python scripts/export_metrics.py
