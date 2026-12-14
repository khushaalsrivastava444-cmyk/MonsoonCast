# Methodology

This page explains every step of the pipeline in the order the code runs it
(`scripts/run_experiment.py` → `monsooncast.pipeline`).

## 1. Question and target

For every 0.25° grid cell of the Central India core monsoon zone (18–25°N, 73–82°E; 29 × 37 =
**1,073 cells**) and every monsoon day, estimate the **probability that the next day's rainfall is
≥ 50 mm**.

- **Threshold.** 50 mm/day is a common "heavy rainfall" threshold in the literature. IMD's own
  categories are: rather heavy 35.6–64.4 mm, heavy 64.5–115.5 mm, very heavy 115.6–204.4 mm,
  extremely heavy ≥ 204.5 mm. So ≥ 50 mm covers the upper "rather heavy" range plus everything
  heavier. The threshold is set in `configs/data.yaml` (`target.threshold_mm`).
- **Season.** Both the issue day *t* and the target day *t + 1* must be in June–September (JJAS).
  Issue days therefore run from 1 June to 29 September.
- **Event rate.** About 3.2% of cell-days (roughly 1 in 30). The problem is imbalanced but not
  extremely rare.

## 2. Data

| Source | What | Used for |
|---|---|---|
| **IMD 0.25° daily gridded rainfall** (Pai et al., 2014), files `RF25_ind{2001..2025}_rfp25.nc` from imdpune.gov.in | 24 h rainfall, all of India | Predictors, target, climatology (both experiments) |
| **ERA5 reanalysis** (Hersbach et al., 2020), hourly, via Earthmover's public Icechunk archive | MSL pressure, total column water vapour, u/v wind at 850 hPa, geopotential height at 500 hPa | Extra predictors in Experiment B only |

**IMD checks** (`monsooncast.data.imd.load_imd`). Every year must have 365/366 days, every year
must use the same grid, and the study box must have **0 missing values** (the code raises an error
otherwise). `-999` fill values and negative values become NaN, never 0. The 2001–2025 archive
passes: 9,131 continuous days, no gaps, no duplicates. A SHA-256 manifest of the files is stored
in the model bundle.

**Buffer.** The box is loaded with **2 extra cells (0.5°) on every side** (33 × 41 cells). The
neighbourhood features of edge cells then use their real neighbours. 16 buffer cells west of
73°E are sea (NaN) and are skipped by the NaN-aware neighbourhood mean/max.

## 3. Day convention and causality (no leakage)

**IMD convention.** The IMD value dated *D* is the rainfall accumulated in the 24 h ending
**08:30 IST (03:00 UTC) on D**, the standard IMD observation window. This was **verified
empirically** with `scripts/check_day_convention.py`. Box-mean IMD rain for JJAS 2018–2019 was
correlated with ERA5 hourly precipitation summed over 24 h windows ending at different hours. The
correlation peaks (r = 0.970) for the window ending at 03 UTC on *D*, and falls to 0.80 for the
window ending at 00 UTC on *D + 1*.

**Forecast timing.**

```
          IMD value dated t                      IMD value dated t+1 (TARGET)
   |------- 24 h -------|  issue time  |---------- 24 h ----------|
 08:30 IST t-1      08:30 IST t   (forecast made)           08:30 IST t+1
                         ^ ERA5 UTC day t-1 ends 05:30 IST on t (Experiment B)
```

- Rainfall predictors use IMD values dated ≤ *t*, all observed by 08:30 IST on *t*.
- The target is the IMD value dated *t + 1*: the next 24 h window, with no overlap.
- ERA5 predictors (Experiment B) use the **UTC-day mean of day t − 1** (00–23 UTC), which ends at
  05:30 IST on *t*, before the issue time. UTC day *t* is never used, because it overlaps the
  target window.
- Climatology predictors come from training years only and depend only on the calendar date.

Tests enforce this. `tests/test_features.py` sets every rainfall value after *t* to 999 and checks
that no feature of day *t* changes. It also checks that ERA5 features come from exactly day
*t − 1* and that the target equals the IMD value of *t + 1*.

## 4. Features (17 in Experiment A, 23 in B)

All features are computed with numpy on the whole (time, lat, lon) cube, with no Python loop over
cells (`monsooncast.features.build_features`), and stored as float32. Building the 3.25 million-row
table takes **about 3 s**. The previous per-cell implementation took about 61 s for 3 years, or
roughly 8.5 min for 25 years.

| Group | Features |
|---|---|
| Rain at the cell | `rain_d0` (day *t*), `rain_d1..d3` (*t−1..t−3*), `rain_sum3d/7d/15d`, `rain_max7d` |
| Neighbourhood on day *t* | `nbr3_mean`, `nbr3_max`, `nbr5_mean`, `nbr5_max` (3×3 / 5×5, buffered grid, NaN-aware) |
| Large scale | `box_mean_d0`: mean rain over all 1,073 cells on day *t* |
| Climatology (train years) | `clim_rain`, `clim_event_freq` for the target calendar day |
| Season | `doy_sin`, `doy_cos` of the target date |
| ERA5, B only (UTC day *t − 1*) | `era5_msl` (hPa), `era5_tcwv` (kg m⁻²), `era5_u850`, `era5_v850`, `era5_wind850` (m s⁻¹), `era5_z500` (gpm) |

The feature table has no missing values. If any appear, the code raises an error; it never fills
with zeros.

## 5. Smoothed climatology (baseline and feature)

`SmoothedClimatology` pools the **training years (2001–2016)** for each cell and **calendar day
(month-day key)**:

1. For each training year, take a centred 15-day (± 7 days) running mean of daily rain and of the
   event indicator (rain ≥ 50 mm).
2. Average the 16 yearly values for each month-day.

Each value therefore pools 16 × 15 = 240 days per cell. Keys are month-days, not day-of-year, so
15 July lines up in leap and non-leap years. The **climatology baseline** is this event frequency,
looked up with vectorised indexing. It is also the reference for the Brier Skill Score, which makes
it a deliberately strong reference.

## 6. Splits

| Split | Years | Used for |
|---|---|---|
| Train | 2001–2016 (16 seasons, 2.08 M rows) | fitting the models and the climatology |
| Calibration | 2017–2019 (3 seasons, 0.39 M rows) | calibrators, decision thresholds |
| Test | 2020–2025 (6 seasons, 0.78 M rows) | final evaluation, used once |

Year ranges are validated as chronological and non-overlapping (`config.Splits`). A `full_data` test
(run locally with `scripts/check_real.py`) retrains the whole pipeline on real IMD data after scrambling every test-year target and checks that all calibrators,
thresholds and calibration-year predictions are identical. This proves the test years are never
used for fitting.

## 7. Models

All hyperparameters are in `configs/experiment.yaml`; the seed is fixed at 42.

- **Baselines:** smoothed climatology; persistence (P(event | rain on *t* ≥ 50 mm) and
  P(event | rain on *t* < 50 mm), estimated on train).
- **Members:** logistic regression (standardised inputs), random forest, XGBoost. **No class
  weighting** (`class_weight`/`scale_pos_weight` are rejected by the code). Weighting inflates
  probabilities, and class imbalance is handled instead by calibration plus the decision threshold.
- **Calibration** on 2017–2019 only: isotonic regression per member (Platt scaling if the
  calibration years had fewer than 500 events).
- **Ensemble:** the plain **mean of the calibrated member probabilities**. No weights are fitted,
  which removes the old practice of fitting weights, calibration and the threshold all on the same
  validation years. **Spread** is the standard deviation across members.
- **Decision threshold:** the probability that maximises CSI on the calibration years, chosen per
  forecast.
- **Rain amount:** XGBoost quantile regression (10/50/90%) of next-day rain. The three quantiles
  are sorted per row so intervals never cross, and test coverage is reported.

## 8. Evaluation (test years, once)

Every forecast is scored on calibrated probabilities. Raw member outputs are reported separately
and labelled UNCALIBRATED.

- **Probability scores:** Brier score; **Brier Skill Score vs the smoothed climatology**; log-loss;
  ROC-AUC; PR-AUC (average precision; the no-skill level equals the base rate, about 0.03);
  reliability diagram and ECE (10 bins).
- **Yes/no scores** at the calibration-chosen threshold: POD, FAR, CSI, ETS.
- **95% confidence intervals** for BSS, PR-AUC and CSI from a **spatial-date block bootstrap**:
  500 resamples of 5-day blocks of dates within a season, keeping all 1,073 cells of a date
  together. This preserves both spatial correlation and day-to-day persistence; a naive
  row bootstrap would give CIs that are far too narrow. B − A differences use the **same
  resamples** (a paired bootstrap).
- Per-year scores, and a map of BSS per grid cell.
- **Sanity checks:** shuffling the test targets must give no skill (BSS ≤ 0, ROC-AUC ≈ 0.5); every
  feature date is before the target date; the calibration years and test years are disjoint.

## 9. Experiments

- **A — IMD only.** Uses only data available at 08:30 IST, so it could run in real time.
- **B — IMD + ERA5.** Identical splits, models, calibration and evaluation, plus six ERA5
  predictors. ERA5 is a reanalysis produced days later, so B is a **retrospective reanalysis
  diagnostic**: it measures whether the large-scale atmospheric state adds information. It is not
  a real-time forecast.

### ERA5 source

The brief proposed the Planette ERA5 archive (`s3://planette-era5/era5/`, daily means). It has
all five variables. However, each chunk there holds 31 days of the whole globe, so a regional
subset would download about 35–40 GB (measured: about 46 s per variable per 20 days, roughly 8 h
in total). The Earthmover Icechunk archive (`s3://earthmover-icechunk-era5/icechunkV2`, "temporal"
groups) stores about 1 year × 12×12 cells per chunk. The same subset takes about 80 s per year
(about 35 min in total) and yields 4.5 MB per year. We therefore use Earthmover's hourly fields
and average the 24 hourly analyses of each UTC day ourselves; the time convention is in the file
attributes. Units: MSL Pa → hPa, geopotential m² s⁻² → gpm (÷ 9.80665), and 850 hPa wind speed
added. ERA5 and IMD share the same 0.25° grid nodes; the code requires an exact coordinate match
and does not interpolate.
