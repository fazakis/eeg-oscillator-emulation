# Does an EEG oscillator tracker need participant-specific calibration? Parameter reuse, startup effects and learned emulation

Reproduction code and numerical results for the IEEE Access manuscript and supplement. The study compares first- and second-minute EKF fits, a parameter set derived from 100 simulations, two observation-based proxies and six learned emulators on the same EEG. Schalk results cover 109 participants. The endpoint is agreement with the tracker, not physiological accuracy.

## Regenerate the paper from the results

No training, EEG download, Octave or GPU is necessary for the tables and figures. On Linux, install Python 3.12 and Poppler (including `pdftoppm`). From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements-cpu.lock
python3.12 -m venv .venv-fig
.venv-fig/bin/pip install -r requirements-figures.txt
bash exhibits/rebuild.sh
```

Files appear in `outputs/`. The checker compares table data rows with the typeset rows, compares the four vector figures by rendering at 144 dpi, and checks both original PNG digests. The distinct environments preserve the plotting versions used for the two sets of figures.

| Item | Command from repository root |
|---|---|
| Table 1 and supplement opening table: discard intervals, including nonattainment | `python exhibits/table1.py` |
| Table 2 and supplement opening table: late absolute frequency RMSE and storage-floor counts | `python exhibits/table2.py` |
| Table 3: estimator NMSE by scoring window | `python exhibits/table3.py` |
| Table 4: five-participant median and range of runtime | `python exhibits/table4.py` |
| Figure 1: conditional cost profiles and fitted noise ratios | `.venv-fig/bin/python exhibits/figure1.py` |
| Figure 2: post-startup errors and retest band | `.venv-fig/bin/python exhibits/figure2.py` |
| Figure 3: C3 waveform and two-sample norm | `.venv-fig/bin/python exhibits/figure3.py` |
| Supplement: relative-convergence figure | `.venv-fig/bin/python exhibits/relative.py` |
| S1: first and five-consecutive-bin crossing percentiles | `python exhibits/s1.py` |
| S3: six reconstructed S3b maps | `.venv-fig/bin/python exhibits/s3b_maps.py` |
| S3: held-out estimator slope maps | `python scripts/slope-maps.py` |
| S3: slope correlations | `python exhibits/s3.py` |
| S5: Schalk and simulated data, both outputs (four tables) | `python exhibits/s5.py` |
| S6: bounded participant scores | `python exhibits/s6.py` |
| S6b: matched and mixed reuse by participant | `python exhibits/s6b.py` |
| S7: first- and second-minute noise ratios and gain complements | `python exhibits/s7.py` |

## Data and results

- [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/): the downloader in `schalk/code/` verifies the provider's checksums. The ocular-only ICA procedure, reviewed components, gain matching and segment boundaries are included. The full task study uses R03–R14; the rest sensitivity check also downloads R01. The first minute of R03 and the second minute used for retest are excluded from matched scoring on R04–R14.
- `simulation/`: seeded 38-channel EEG reconstruction and oscillator tracking. This is a reconstruction of the published design, not the original authors' simulator. `emulation/code/` contains the six architectures, held-out training and scoring code, and fitted models for transfer. Their training labels come from the bounded tracker.
- `calibration/results/`: machine-readable companion to the supplement, organized by protocol name. `octave-audit/` contains the conditional grids and SQP endpoints; `endpoint-stability/` and `equal-minute/` contain half-minute fits, near-optimal pairs, and task/rest retests. `all-startup/`, `retest-proxies/` and `restart-summary/` contain window scores, precision checks, noise ratios, gains and reset times. `new-analysis/` contains the relative-convergence curves, estimator scores, and the plotted trace excerpt. `absolute/` contains tolerance events and late-run scores; `matched-reuse/` contains the 1,500 synthetic starts, the 100 selected fits and their independently evaluated channel costs, participant scores and reset-level results. The archived protocols retain their original terminology. `timing/` contains the measured participant-level durations, not machine-monitoring logs.
- `results/`: recording- and channel-level results, synthetic calibration parameters, slope estimates, and measurements from the synthetic preprocessing sweep. Amplitudes are in arbitrary units on simulations and in µV on Schalk after undoing the input gain. A storage-limited difference is not a physiological validation.
- `reference/`: [Kostoglou and Müller-Putz's original MATLAB sources](https://github.com/kyriakikostoglou/EKF-Oscillator-Tracking/tree/f6af8352d39a6ad99d40618acfcff9fc37a6a295), distributed under their MIT license. The calibration evaluates the original GA_EKFOT objective in GNU Octave with a compiled inner loop and an interpreted check on the selected fit. The best of 15 seeded SQP starts is not a proven global optimum or a run of MATLAB's GA/fmincon. The coordinate template comes from [MNE-Python](https://github.com/mne-tools/mne-python/blob/v1.7.1/mne/channels/data/montages/standard_1005.elc), with attribution in `simulation/MONTAGE-LICENSE`.

## Rerun from recordings

In addition to the CPU environment, install a C++17 compiler, Eigen 3 headers and GNU Octave (reference: 8.4). On Linux the compiled objective uses Octave's MEX ABI. Set `EIGEN_INCLUDE` if Eigen is not in `/usr/include/eigen3`. Use the separate simulation environment for seeded data generation:

```sh
python3.12 -m venv .venv-sim
.venv-sim/bin/pip install -r requirements-simulation.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash scripts/build.sh
bash calibration/build.sh
```

For the reference training and full neural scoring backend, use the CUDA build of PyTorch 2.11.0 (CUDA 13.0); CPU regression checks use `requirements-cpu.lock`. Run full training in a separate clone: it writes refitted model files. Do not mix regenerated and distributed weights in the same validation.

```sh
bash scripts/reproduce.sh
.venv-sim/bin/python simulation/sweep_full.py
python calibration/run.py all --jobs 4
```

The local calibration runner executes, in dependency order, `profiles`, `halves`, `retests`, `cohort`, `absolute`, and `matched`. Run a stage separately with `python calibration/run.py STAGE` after its prerequisites. Use `--octave PATH` for a non-default Octave executable. Generated calibration files stay in the stage directories; the archived measurements in `calibration/results/` are separate. The bounded filter fixes measurement intensity at the calibration mean square and caps Q/R at 1,000. Matched uncapped reuse instead pools normalized uncapped simulation fits; it uses no Schalk data to choose parameters.

**Compute:** The reference system used an Intel Core i9-14900 and RTX 5090 (32 GB). Allow at least 100 GB for regenerated recordings, with further space for held-out predictions and intermediate arrays. The CPU tables/figures run in seconds; the complete study includes hundreds of model fits and thousands of SQP starts. A full serial end-to-end wall time is not measured. On the five reported workloads the median 15-start human calibration took 17.5 s with parallel starts and 121.6 s with serial starts. To repeat the timing workloads after data preparation:

```sh
(cd calibration/timing && CUDA_VISIBLE_DEVICES='' taskset -c 4 python timing.py)
python calibration/timing/octave_benchmark.py parallel
python calibration/timing/octave_benchmark.py serial
```

Run on an otherwise idle machine and adapt CPU affinities to its topology if necessary. Compare durations only on equivalent hardware/workloads.

## Smoke tests

```sh
.venv-sim/bin/python tests/synthetic.py
python tests/schalk.py
bash tests/calibration.sh
```

[Verification](VERIFICATION.md) gives the measured results. The calibration test reruns seed 21000 and S001 from the prepared recordings, not from archived optimization endpoints. It evaluates all grid points and starts, independently checks the winning cost, and compares S001's two post-startup matched-reuse outputs on all eleven held-out runs. Set `OCTAVE` and `JOBS` to change the executable and parallelism. `python scripts/verify_metrics.py` independently recombines channel-level emulator metrics.

For attribution, see [the oscillator-tracking study](https://doi.org/10.1371/journal.pcbi.1014112), [the BCI2000 dataset paper](https://doi.org/10.1109/TBME.2004.827072) and [CITATION.cff](CITATION.cff).
