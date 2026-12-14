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

## Real data only, and IMD redistribution (2026-12-14)
- **Real data only.** The generated-data test module was deleted, with every use of it. CI unit tests use small hand-written arrays defined inside the test files. Tests that need the real files are marked `@pytest.mark.full_data`; CI skips them, and `scripts/check_real.py` runs them locally before each release.
- **No IMD values are committed, not even a test sample.** IMD's gridded-data download page asks for a citation (Pai et al., 2014) but states no licence for redistribution. IMD's data-supply undertakings forbid passing data to third parties, and the IRI Data Library states that it has no IMD permission to redistribute. An email asking IMD whether a small test sample may be committed has been drafted but not sent.
- **The serving files hold forecasts and scores only.** `rain_d0` and `target_rain` were removed from `artifacts/serving/test_predictions.parquet`, and the quantile columns are dropped because the app no longer uses them. The app no longer shows observed-rain maps, and spread vs error is published as a decile score table. `tests/test_app.py` enforces this.
- **Git history is not rewritten.** Commit `5c8917f` (branch `real-data-cleanup`) added a serving parquet with observed IMD values (`rain_d0`, `target_rain`). That commit is reachable from `real-data-cleanup` and `real-data-only`. The plan is to squash-merge into master, so master never contains it, and then delete both branches on GitHub.

## Sensitivity runs (`reports/sensitivity.md`)
Each finished run was saved to `reports/sensitivity.json` as it completed. The chain was stopped on 2026-12-08 because of the time limit.

| Analysis | Experiment A | Experiment B |
|---|---|---|
| Rolling origin 2018–2025 | done (8/8 years) | 2018–2024 done; **2025: not run (time limit)** |
| Thresholds 64.5 mm, 115.6 mm, per-cell p95 | done | **not run (time limit)** |
| Lead 2 and 3 days | done | **not run (time limit)** |

The main Experiment B results (≥ 50 mm, lead 1, test 2020–2025) are complete and are in `reports/results.md`.
