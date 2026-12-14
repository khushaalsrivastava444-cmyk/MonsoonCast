# Data dictionary

## Feature table (`monsooncast.features.build_features`)

One row = one grid cell on one issue day *t* (1 June – 29 September, 2001–2025):
1,073 cells × 3,025 days = **3,245,825 rows**. All feature columns are float32.

| Column | Unit | Definition |
|---|---|---|
| `date` | date | Issue day *t* (forecast made 08:30 IST on *t*) |
| `target_date` | date | *t + 1* |
| `year` | – | Year of *t* (decides the split) |
| `lat`, `lon` | ° | Cell centre (0.25° IMD grid) |
| `rain_d0` | mm | IMD rain dated *t* (24 h ending 08:30 IST on *t*) |
| `rain_d1`, `rain_d2`, `rain_d3` | mm | IMD rain dated *t−1*, *t−2*, *t−3* |
| `rain_sum3d`, `rain_sum7d`, `rain_sum15d` | mm | Sum of IMD rain over the last 3 / 7 / 15 days, ending *t* |
| `rain_max7d` | mm | Maximum daily rain over the last 7 days, ending *t* |
| `nbr3_mean`, `nbr3_max` | mm | Mean / max of rain on *t* in the 3×3 cells around the cell (buffered grid, sea cells ignored) |
| `nbr5_mean`, `nbr5_max` | mm | Same for 5×5 |
| `box_mean_d0` | mm | Mean rain on *t* over all 1,073 box cells |
| `clim_rain` | mm | Smoothed training-years (2001–2016) mean rain for the cell and the target calendar day (± 7 days) |
| `clim_event_freq` | 0–1 | Smoothed training-years frequency of rain ≥ 50 mm for the cell and target calendar day |
| `doy_sin`, `doy_cos` | – | sin / cos(2π · day-of-year(*t+1*) / 365.25) |
| `era5_msl` | hPa | **B only.** ERA5 mean sea-level pressure, UTC-day mean of *t − 1* |
| `era5_tcwv` | kg m⁻² | **B only.** Total column water vapour, UTC day *t − 1* |
| `era5_u850`, `era5_v850` | m s⁻¹ | **B only.** Zonal / meridional wind at 850 hPa, UTC day *t − 1* |
| `era5_wind850` | m s⁻¹ | **B only.** √(u² + v²) of the 850 hPa hourly winds, UTC-day mean |
| `era5_z500` | gpm | **B only.** Geopotential height at 500 hPa, UTC day *t − 1* |
| `target_rain` | mm | IMD rain dated *t + 1* (the quantity being forecast) |
| `target_event` | 0/1 | 1 if `target_rain` ≥ 50 mm |

## Model bundle (`artifacts/experiment_<X>/model_bundle.joblib`)

| Key | Content |
|---|---|
| `data_source`, `label` | e.g. "IMD observed 0.25° daily gridded rainfall"; "antecedent observed rainfall" / "retrospective reanalysis diagnostic" |
| `splits` | train / calibration / test years |
| `features`, `feature_medians`, `feature_ranges` | Feature list, plus medians and ranges on the training years (the API fills missing inputs with the medians) |
| `members` | Fitted estimators, each with its calibrator (isotonic or Platt) and CSI-optimal threshold |
| `ensemble` | Mean of calibrated members and its threshold |
| `climatology`, `persistence` | Baselines |
| `quantile_model` | XGBoost 10/50/90% rain quantiles (sorted, no crossing) |
| `thresholds`, `calibration_methods`, `base_rates`, `fit_seconds`, `seed`, `config` | As named |
| `data_manifest` | IMD file names, years, day counts and SHA-256 |
| `era5_files` | ERA5 file names (B) |

## Results (`artifacts/experiment_<X>/results.json`, copied to `artifacts/serving/results_<X>.json`)

- `calibrated.<forecast>`: `brier`, `bss_vs_climatology`, `log_loss`, `roc_auc`, `pr_auc`,
  `ece`, `reliability` (10 bins), `threshold`, `pod`, `far`, `csi`, `ets`, plus `*_ci95` for BSS,
  PR-AUC and CSI.
- `uncalibrated_members.<member>`: raw-output scores, for reference only.
- `per_year.<year>`: base rate, number of events, and ensemble / climatology / persistence scores.
- `cell_bss_summary`, `quantile_regression` (coverage, width, crossings), `sanity`, `base_rates`,
  `thresholds`, `runtime_seconds`, `coverage` (IMD audit).

## Serving files (`artifacts/serving/`, committed)

| File | Used by |
|---|---|
| `model_bundle.joblib` | API (Experiment A, the version usable in real time) |
| `test_predictions.parquet` | App. Forecasts only: `date`, `lat`, `lon`, `p_climatology`, `p_A`, `spread_A`, `p_B`, `spread_B` for the 2020–2025 test days |
| `results_*.json`, `feature_importance_*.json`, `cell_bss_*.csv`, `comparison.json` | App (scores, skill maps, B − A) |
| `spread_error_*.json` | App: mean member spread and mean \|probability − outcome\| per spread decile |
| `provenance.json` | App: data source, splits, target, training date and number of input files per experiment |

No serving file contains observed IMD rainfall values; `tests/test_app.py` checks this.
