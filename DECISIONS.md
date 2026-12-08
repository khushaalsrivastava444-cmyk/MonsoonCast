# Decisions log

Choices made during the real-data cleanup, with the reason for each.

## Data and target
- **Target ≥ 50 mm/day, lead 1 day.** This is a common research threshold, not IMD "heavy" (64.5 mm). IMD thresholds are covered in the sensitivity runs.
- **IMD day convention.** The value dated D is the 24 h ending 03 UTC on D. This was verified against ERA5 hourly precipitation (r = 0.97); see `scripts/check_day_convention.py`.
- **ERA5 source: Earthmover public Icechunk store** rather than Planette. Planette's daily Zarr is chunked globally (about 35–40 GB and about 8 h for our box), while Earthmover's hourly temporal chunks gave about 4.5 MB per year.
- **ERA5 causality.** Only the UTC day t−1 mean is used for issue day t, because it ends before the 08:30 IST issue time.

## Method
- **Splits:** train 2001–2016, calibrate 2017–2019, test 2020–2025. Calibrators and thresholds see only the calibration years.
- **No class weights.** They distort probabilities. Imbalance is handled by calibration plus a CSI-optimal threshold.
- **Ensemble = mean of the calibrated members.** It is simple and has no extra fitted weights.
- **Random forest kept rather than HistGradientBoosting.** HGB was 5× faster but slightly worse (BSS 0.080 vs 0.088).
- **The quantile model is fitted on a 20% sample of the training rows.** Fitting on all rows took 637 s; coverage is reported.

## Sensitivity runs (`reports/sensitivity.md`)
Each finished run was saved to `reports/sensitivity.json` as it completed. The chain was stopped on 2026-12-08 because of the time limit.

| Analysis | Experiment A | Experiment B |
|---|---|---|
| Rolling origin 2018–2025 | done (8/8 years) | 2018–2024 done; **2025: not run (time limit)** |
| Thresholds 64.5 mm, 115.6 mm, per-cell p95 | done | **not run (time limit)** |
| Lead 2 and 3 days | done | **not run (time limit)** |

The main Experiment B results (≥ 50 mm, lead 1, test 2020–2025) are complete and are in `reports/results.md`.
