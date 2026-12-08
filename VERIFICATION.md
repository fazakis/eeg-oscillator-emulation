# Verification

Reference documents: **Does an EEG oscillator tracker need participant-specific calibration? Parameter reuse, startup effects and learned emulation**, IEEE Access format (11 pages), and its 19-page supplement. SHA-256:

- Manuscript: `c8caab7aa8cb2e4db86f42aa63e12c81ffcd0a28f20ed91eebae244400f256c0`
- Supplement: `2455028338060d3c534a160bb4dfaaeb819c7871ed1cb19899cabb64fe6c0fb8`

## Tables and figures

`bash exhibits/rebuild.sh` regenerates every displayed table and figure using the distributed measurements. The two tables at the front of the supplement repeat manuscript Tables 1 and 2. All **13 distinct table bodies** match the corresponding LaTeX data cells and row order after whitespace normalization. All **four vector figures** match the manuscript/supplement at every pixel when rendered by Poppler at 144 dpi; PDF timestamps are not compared. Both **PNG figures** match byte-for-byte. No fitting or EEG download is used for these tests.

## Representative experiment checks on CPU

Use the environments, build commands, and BLAS thread settings in the README.

| Command | Observations checked |
|---|---|
| `.venv-sim/bin/python tests/synthetic.py` | All 38 channels of seed 21000. EKF frequency/amplitude slope correlations 0.8361909876 / 0.7794105787; Hilbert 0.8196057810 / 0.7544689461. Absolute differences from the stored decimal values are below 5e-10. |
| `python tests/schalk.py` | The twelve checksum-verified task EDFs for S001, ocular ICA, signal gain, bounded calibration and all six emulators. CPU frequency/amplitude NMSEs satisfy the regression bounds below. |
| `bash tests/calibration.sh` | Both cases' 165-point objective grids and all 15 SQP endpoints per case. Grid and endpoint costs agree within the 1e-9 objective-check tolerance. Independent evaluation of each winning parameter vector uses the interpreted Octave source. |
| `(cd calibration/timing && CUDA_VISIBLE_DEVICES='' taskset -c 4 python timing.py 1)` | S001 single-thread replay: forest 22.0 s and GP 16.1 s, compared with archived 22.4 s and 16.2 s. Timings are plausibility checks, not equality tests. |

Seed 21000 selected start **10**, Q/R **7.2715108452e9**, objective **0.0868734591612271**. S001 selected start **14**, Q/R **4.9681769537e19**, objective **0.112713602334365**. For S001, applying the simulation-derived uncapped parameter set on all R04–R14 runs yielded post-5-s NMSE **0.000132789447** for frequency and **7.29628e-27** for amplitude. The latter is a double-precision diagnostic: amplitude is **indistinguishable at storage precision**. The test compares both outputs to their individual result rows; it does not divide by an unresolved retest error.

| S001 model | Stored frequency / amplitude NMSE | CPU frequency / amplitude NMSE |
|---|---|---|
| Ridge | 0.39580233 / 0.00003496357 | 0.39580233 / 0.00003496357 |
| Random forest | 0.06616030 / 0.00307336 | 0.06616030 / 0.00307336 |
| Approximate GP | 0.07328252 / 0.00002741427 | 0.07328253 / 0.00002741427 |
| CNN | 0.59348642 / 0.03253180 | 0.59352183 / 0.03253172 |
| TCN | 0.42053998 / 0.02838100 | 0.42053816 / 0.02838137 |
| LSTM | 0.23506038 / 0.01574930 | 0.23509037 / 0.01574946 |

The largest emulator CPU difference is 0.0128% relative (LSTM frequency). Holding the model and inputs fixed and using the reference GPU backend recovers the stored S001 scores. The CPU test uses a 0.02% relative regression tolerance for the GP and waveform networks; this is a software check, not an agreement threshold in the paper. The manuscript's tighter tolerance for validating interpreted versus compiled *objective values* is tested separately.

These are clean-rebuild and representative-experiment checks. They do not constitute a second training of all models or a second optimization of every calibration in the cohort.
