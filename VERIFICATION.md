# Verification — IEEE Access manuscript version

The reference is the 12-page, two-column manuscript (PDF SHA-256 prefix `f6beb818f7c7169b`). No changes to the manuscript or the recorded scores are needed.

- **Paper artifacts:** `bash scripts/check_artifacts.sh` regenerates Figures 1–5 from the numeric results and the 12 formatted data rows of Tables I and II from the per-recording and per-participant CSVs. All seven outputs match their manuscript-source SHA-256 digests.
- **Synthetic:** `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-sim/bin/python tests/synthetic.py` reproduces the complete 38-channel seed 21000. EKF frequency/amplitude correlations: 0.8361909876 / 0.7794105787; Hilbert: 0.8196057810 / 0.7544689461. Absolute differences from the stored decimal values are below 5e-10.
- **Real EEG:** `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/schalk.py` uses S001's 12 checksum-verified EDF files, ICA components 18 and 19 (zero-based), and the refitted EKF. The participant gain (0.0655046857143794) and all five EKF calibration parameters match the archived evaluation.

S001 NMSE (frequency / amplitude), original and CPU rerun:

| Model | Original | CPU |
|---|---:|---:|
| Ridge | 0.39580233 / 0.00003496357 | 0.39580233 / 0.00003496357 |
| Random forest | 0.06616030 / 0.00307336 | 0.06616030 / 0.00307336 |
| Approximate GP | 0.07328252 / 0.00002741427 | 0.07328253 / 0.00002741427 |
| CNN | 0.59348642 / 0.03253180 | 0.59352183 / 0.03253172 |
| TCN | 0.42053998 / 0.02838100 | 0.42053816 / 0.02838137 |
| LSTM | 0.23506038 / 0.01574930 | 0.23509037 / 0.01574946 |

The initial CPU check used a 0.01% relative tolerance and flagged LSTM frequency (0.01276% difference). Holding the clean EEG, weights, scoring code, and EKF targets fixed and switching only inference back to the original CUDA backend reproduced all eight GP/network NMSEs exactly on this participant. The documented CPU regression bound is 0.02%; it is not a tolerance stated by the manuscript. The CUDA check retains a 1e-10 relative bound. No scores are substituted or averaged across backends.

These are representative reruns, not a second training of all 600 held-out model fits or a second external evaluation of all 109 participants.
