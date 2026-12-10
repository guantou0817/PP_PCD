### Table A. Correctness and denoising quality (WADS seq. 11, 5 scans; precision/recall on snow label 110; mismatches vs. the Python reference)

| Filter | Label files | Mismatches | Kept (%) | Precision | Recall | Seq. time (ms) |
|---|---|---|---|---|---|---|
| ROR | 155 | 0 | 75.828 | 0.144 | 0.313 | 109.529 |
| SOR | 155 | 0 | 69.691 | 0.150 | 0.409 | 109.374 |
| DROR | 155 | 0 | 89.802 | 0.788 | 0.726 | 110.972 |
| DSOR | 155 | 0 | 82.833 | 0.578 | 0.884 | 109.537 |

### Table B. End-to-end speedup over the sequential baseline (geometric mean over 4 filters × 5 scans)

| Config | T=1 | T=2 | T=4 | T=6 | T=8 |
|---|---|---|---|---|---|
| P1 static | 0.98 | 1.82 | 3.05 | 3.13 | 3.63 |
| P2 dynamic | 0.98 | 1.85 | 3.20 | 3.91 | 4.36 |
| P2 guided | 0.98 | 1.81 | 3.02 | 3.57 | 4.09 |
| P3 KD order + dynamic | 1.11 | 2.08 | 3.31 | 4.28 | 4.77 |
| P4 LPT, W=N_j | 1.11 | 2.05 | 3.35 | 3.62 | 4.04 |
| P5 LPT, W=N_j·V_j | 1.09 | 2.01 | 3.10 | 3.30 | 3.90 |

### Table C. Speedup per filter at T=8

| Config | ROR | SOR | DROR | DSOR |
|---|---|---|---|---|
| P1 static | 3.58 | 3.60 | 3.72 | 3.61 |
| P2 dynamic | 4.40 | 4.46 | 4.28 | 4.28 |
| P2 guided | 4.20 | 4.15 | 4.07 | 3.96 |
| P3 KD order + dynamic | 4.92 | 4.72 | 4.71 | 4.73 |
| P4 LPT, W=N_j | 4.04 | 4.05 | 4.04 | 4.01 |
| P5 LPT, W=N_j·V_j | 3.88 | 3.94 | 3.92 | 3.85 |

### Table D. Load-imbalance ratio λ = max busy / mean busy (mean over filters)

| Config | T=1 | T=2 | T=4 | T=6 | T=8 |
|---|---|---|---|---|---|
| P1 static | 1.000 | 1.014 | 1.062 | 1.300 | 1.289 |
| P2 dynamic | 1.000 | 1.005 | 1.008 | 1.023 | 1.024 |
| P2 guided | 1.000 | 1.011 | 1.047 | 1.125 | 1.103 |
| P3 KD order + dynamic | 1.000 | 1.003 | 1.013 | 1.018 | 1.026 |
| P4 LPT, W=N_j | 1.000 | 1.019 | 1.059 | 1.264 | 1.241 |
| P5 LPT, W=N_j·V_j | 1.000 | 1.016 | 1.073 | 1.303 | 1.237 |

### Table E. Time breakdown at T=8 (mean over filters and scans)

| Config | KD build (ms) | Planning (ms) | Filtering (ms) | Total (ms) | Build share (%) |
|---|---|---|---|---|---|
| sequential | 16.02 | 0.00 | 94.67 | 109.85 | 14.58 |
| P1 static | 8.11 | 0.08 | 22.95 | 31.03 | 26.14 |
| P2 dynamic | 8.16 | 0.08 | 17.49 | 25.59 | 31.89 |
| P2 guided | 8.16 | 0.08 | 19.60 | 27.55 | 29.61 |
| P3 KD order + dynamic | 8.10 | 0.03 | 15.71 | 23.60 | 34.31 |
| P4 LPT, W=N_j | 8.00 | 0.04 | 19.26 | 27.24 | 29.35 |
| P5 LPT, W=N_j·V_j | 8.01 | 1.89 | 18.54 | 28.44 | 28.16 |

### Table F. Scalability: speedup at the largest thread count vs. cloud size (merged consecutive scans; geometric mean over filters). First row: sequential time.

| Config | 115k | 231k | 464k | 927k | 1851k |
|---|---|---|---|---|---|
| sequential time (ms) | 109.59 | 253.56 | 641.13 | 1341.62 | 2976.77 |
| P1 static | 3.53 | 3.81 | 3.79 | 3.83 | 3.60 |
| P2 dynamic | 4.31 | 4.43 | 4.50 | 4.24 | 3.11 |
| P2 guided | 3.96 | 4.25 | 4.42 | 4.18 | 3.21 |
| P3 KD order + dynamic | 4.93 | 4.98 | 5.07 | 5.10 | 4.96 |
| P4 LPT, W=N_j | 4.05 | 4.19 | 4.26 | 4.36 | 4.44 |
| P5 LPT, W=N_j·V_j | 3.85 | 4.06 | 4.16 | 4.27 | 4.31 |

### Table G. λ vs. cloud size (mean over filters)

| Config | 115k | 231k | 464k | 927k | 1851k |
|---|---|---|---|---|---|
| P1 static | 1.297 | 1.240 | 1.268 | 1.245 | 1.189 |
| P2 dynamic | 1.018 | 1.028 | 1.022 | 1.033 | 1.018 |
| P2 guided | 1.121 | 1.102 | 1.046 | 1.035 | 1.172 |
| P3 KD order + dynamic | 1.025 | 1.028 | 1.023 | 1.027 | 1.036 |
| P4 LPT, W=N_j | 1.238 | 1.276 | 1.279 | 1.275 | 1.258 |
| P5 LPT, W=N_j·V_j | 1.175 | 1.257 | 1.256 | 1.255 | 1.213 |

