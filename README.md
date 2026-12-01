# Emulating an extended Kalman filter for EEG frequency and amplitude: transfer from simulation to motor recordings

Reproduction code and results for the IEEE Access manuscript version. Six regressors learn the frequency and amplitude traces of a calibrated oscillator tracker. The synthetic study holds out each of 100 complete recordings; the external evaluation uses fixed models on 109 Schalk participants. The endpoint is agreement with the EKF, not validation against physiological ground truth.

## Install

Use **Python 3.12** on Linux, a C++ compiler, and Git. From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python3.12 -m venv .venv-sim
.venv-sim/bin/pip install -r requirements-simulation.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash scripts/build.sh
```

The simulator and estimators use separate NumPy versions, as in the two original stages. The CPU wheel is sufficient for figures, tables and small checks. For full training or the reference neural inference backend, install the matching **CUDA** build of PyTorch 2.11.0 instead of the CPU wheel. Do not mix regenerated weights with the shipped weights during a validation run; run full training in a separate clone.

## Paper tables and figures

These use only the results distributed here; no training, patient recordings or GPU are required. Outputs are written to `outputs/`.

| Manuscript item | Command |
|---|---|
| Table I: synthetic NMSE, IQR and RMSE | `python scripts/synthetic-table.py` |
| Table II: Schalk NMSE, IQR and physical RMSE | `python scripts/schalk-table.py` |
| Figure 1: held-out synthetic errors | `python scripts/synthetic-nmse.py` |
| Figure 2: EKF and ridge on Cz | `python scripts/ridge-example.py` |
| Figure 3: first-seed slope maps | `python scripts/slope-maps.py` |
| Figure 4: real versus synthetic errors | `python scripts/schalk-nmse.py` |
| Figure 5: S001 C3 example | `python scripts/schalk-traces.py` |

`bash scripts/check_artifacts.sh` executes all seven commands. The SHA-256 manifest checks the two tables' LaTeX data rows and the five original manuscript PNGs byte-for-byte. `python scripts/verify_metrics.py` independently recombines all 45,600 synthetic and 83,712 real channel rows into the 1,200 recording and 1,308 participant scores, and recomputes paired bootstrap comparisons.

## Reproduce the experiments

- `simulation/`: seeded 500 Hz EEG generator, calibration, oscillator tracker, full-rate robust slopes and Hilbert comparison. Signal seeds are 21000–21099 and calibration seeds are 42000–42099. The generator reconstructs the published simulation design; it is **not** the original authors' unreleased generator.
- `emulation/code/`: features, six model definitions, training loops, and held-out scoring. The six weights alongside `predict.py` are final fits on all 100 recordings, not held-out predictions. Training time-point seeds are 91000–91099. All architecture, optimizer, random-feature, and chunk-sampling settings are in the corresponding training scripts.
- `schalk/code/`: downloads the original [PhysioNet data, version 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) and verifies the provider's SHA-256 checksums. Fits 32-component ocular ICA on the first calibration minute. The fixed zero-based reviewed component indices are in `reviewed.txt`. The gain uses the pooled synthetic first-minute RMS in `synth-rms.txt`; the full runner recomputes this value. Real EEG and materialized model predictions are not distributed.
- `results/`: per-recording and per-electrode errors/slopes; actual synthetic and real calibration parameters; reviewed component indices and calibration gains; the numeric trace excerpts plotted in Figures 2 and 5; S3b correlations and slopes, plus the 5,760-row auxiliary synthetic preprocessing sweep.
- `reference/`: the six MATLAB files of the [reference tracker](https://github.com/kyriakikostoglou/EKF-Oscillator-Tracking/tree/f6af8352d39a6ad99d40618acfcff9fc37a6a295), including their original MIT license. The EKF C++ implementation follows this tracker. The electrode coordinate template is from [MNE-Python 1.7.1](https://github.com/mne-tools/mne-python/blob/v1.7.1/mne/channels/data/montages/standard_1005.elc); see `simulation/MONTAGE-LICENSE`. For data attribution see Schalk et al., [BCI2000](https://doi.org/10.1109/TBME.2004.827072). For the underlying oscillator-tracking study see [Kostoglou et al.](https://doi.org/10.1371/journal.pcbi.1014112).

**Full run:** `bash scripts/reproduce.sh` rebuilds all synthetic recordings, runs all six leave-one-recording-out analyses, refits all models, downloads Schalk task runs 03–14 and scores real participants. Regenerated CSVs appear in `outputs/`, separate from the shipped results. To run the auxiliary 20-recording factorial sweep, use `.venv-sim/bin/python simulation/sweep_full.py` after building the two C++ libraries. Its 720 output files in `generated/simulation/` each contain eight (sampling rate, standardization) conditions.

**Requirements and time:** Reference hardware: Intel Core i9-14900 and RTX 5090 (32 GB). Allow at least 100 GB of free disk for a complete run and substantial RAM for parallel calibration and loading 100 recordings during training. The original, overlapping pipelines ran on the order of tens of minutes per study on this hardware. The sequential runner is not a speed benchmark. CPU training of every fold takes substantially longer; no full CPU runtime is claimed. Regenerating the seven paper artifacts takes seconds. The two representative CPU tests take a few minutes on reference hardware, plus the EDF download.

## Representative checks

Run in a fresh clone after installing both environments and compiling:

```sh
.venv-sim/bin/python tests/synthetic.py
python tests/schalk.py
```

The first command regenerates seed 21000 from scratch, recalibrates the EKF and checks the four channel-slope correlations against the shipped CSV (absolute tolerance 5e-10 for its decimal precision). The second downloads S001's 12 task files, fits ICA, removes the two selected components, recalibrates the EKF and recomputes all 12 participant NMSEs. The manuscript does not specify a CPU-versus-CUDA tolerance for emulator NMSE. The CPU test uses a relative regression threshold of 0.02% for the GP and waveform networks; see [verification results](VERIFICATION.md) for the actual differences and the stricter reference-backend comparison. With the reference CUDA build, `python tests/schalk.py --cuda` checks the same evaluation against the original backend.

**Optional upstream parity:** After both checks, run `python scripts/parity_input.py`, `octave-cli -qf reference/check.m` and `.venv-sim/bin/python simulation/parity.py`. These compare the independently implemented tracker with the upstream Octave-compatible code on every first-seed channel and the complete S001 C3 run-04 trace.

**Use a frozen estimator without an EKF:** `python emulation/code/predict.py eeg.npy estimates.npz --model GP --rate 500` accepts a channels-by-samples array at the stated native rate. Inputs must use the training amplitude scale; native real EEG in microvolts requires the documented calibration gain. For an already filtered and resampled signal, use `--prepared --rate 120`. The predictor provides estimates, not physiological labels.

For the exact CPU test installation on Linux x86-64, use `pip install -r requirements-cpu.lock` in the empty main environment. The reference GPU build uses CUDA 13.0 and cuDNN 9.19 with PyTorch 2.11.0.
