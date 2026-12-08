# Sensitivity and robustness (real data)

Ensemble = mean of calibrated members; BSS is relative to the smoothed climatology of the same event definition.
95% CIs: spatial-date block bootstrap, 200 resamples (500 for the main-run rows: >= 50 mm, lead 1).

## Experiment A: rolling-origin evaluation

Train 2001..Y−4, calibrate Y−3..Y−1, test Y.

| Test year | Base rate | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Climatology PR-AUC | CSI |
|---|---|---|---|---|---|
| 2018 | 0.0277 | 0.063 [0.037, 0.102] | 0.178 [0.099, 0.254] | 0.070 | 0.123 |
| 2019 | 0.0445 | 0.099 [0.077, 0.120] | 0.303 [0.246, 0.363] | 0.184 | 0.206 |
| 2020 | 0.0296 | 0.107 [0.067, 0.137] | 0.242 [0.118, 0.321] | 0.060 | 0.195 |
| 2021 | 0.0272 | 0.069 [0.042, 0.108] | 0.167 [0.101, 0.242] | 0.062 | 0.130 |
| 2022 | 0.0425 | 0.111 [0.042, 0.163] | 0.280 [0.160, 0.365] | 0.106 | 0.191 |
| 2023 | 0.0324 | 0.101 [0.069, 0.136] | 0.267 [0.194, 0.337] | 0.108 | 0.171 |
| 2024 | 0.0364 | 0.076 [0.039, 0.106] | 0.241 [0.174, 0.312] | 0.132 | 0.167 |
| 2025 | 0.0368 | 0.059 [0.043, 0.082] | 0.172 [0.139, 0.210] | 0.077 | 0.131 |

Ensemble BSS across the 8 origins run: mean 0.086, min 0.059, max 0.111; positive in 8/8 years.

## Experiment A: event definition (test 2020–2025)

| Event | Test base rate | Test events | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Climatology PR-AUC | CSI |
|---|---|---|---|---|---|---|
| ge_50mm | 0.0342 | 26,611 | 0.089 [0.072, 0.105] | 0.228 [0.193, 0.263] | 0.082 | 0.165 |
| ge_64.5mm | 0.0199 | 15,519 | 0.082 [0.066, 0.096] | 0.195 [0.165, 0.231] | 0.058 | 0.147 |
| ge_115.6mm | 0.0043 | 3,358 | 0.050 [0.039, 0.064] | 0.103 [0.078, 0.134] | 0.019 | 0.092 |
| per_cell_p95 | 0.0587 | 45,742 | 0.070 [0.059, 0.082] | 0.196 [0.173, 0.225] | 0.071 | 0.154 |

## Experiment A: lead time (≥ 50 mm, test 2020–2025)

| Lead (days) | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Persistence BSS | CSI |
|---|---|---|---|---|
| 1 | 0.089 [0.072, 0.105] | 0.228 [0.193, 0.263] | 0.024 | 0.165 |
| 2 | 0.025 [0.016, 0.035] | 0.127 [0.097, 0.159] | -0.010 | 0.098 |
| 3 | 0.013 [0.006, 0.020] | 0.106 [0.082, 0.136] | -0.015 | 0.084 |

## Experiment B: rolling-origin evaluation

Train 2001..Y−4, calibrate Y−3..Y−1, test Y.

| Test year | Base rate | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Climatology PR-AUC | CSI |
|---|---|---|---|---|---|
| 2018 | 0.0277 | 0.077 [0.052, 0.112] | 0.198 [0.123, 0.263] | 0.070 | 0.142 |
| 2019 | 0.0445 | 0.112 [0.085, 0.133] | 0.324 [0.264, 0.385] | 0.184 | 0.217 |
| 2020 | 0.0296 | 0.115 [0.073, 0.151] | 0.259 [0.117, 0.350] | 0.060 | 0.197 |
| 2021 | 0.0272 | 0.074 [0.044, 0.115] | 0.175 [0.104, 0.252] | 0.062 | 0.131 |
| 2022 | 0.0425 | 0.127 [0.046, 0.187] | 0.307 [0.167, 0.403] | 0.106 | 0.199 |
| 2023 | 0.0324 | 0.119 [0.076, 0.157] | 0.291 [0.219, 0.360] | 0.108 | 0.192 |
| 2024 | 0.0364 | 0.093 [0.051, 0.124] | 0.262 [0.190, 0.330] | 0.132 | 0.185 |

Ensemble BSS across the 7 origins run: mean 0.103, min 0.074, max 0.127; positive in 7/7 years.

**Not run (time limit):** Experiment B rolling origin 2025; Experiment B event-definition and lead-time variants (only Experiment A was planned for those). See `DECISIONS.md`.
