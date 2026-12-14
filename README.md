# MonsoonCast

[![tests](https://github.com/khushaalsrivastava444-cmyk/MonsoonCast/actions/workflows/tests.yml/badge.svg)](https://github.com/khushaalsrivastava444-cmyk/MonsoonCast/actions/workflows/tests.yml)
[![API on Render](https://img.shields.io/badge/API-Render-009688.svg)](https://monsooncast-api.onrender.com/docs)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://monsooncast-popwidywnbpu3rgwkn5skh.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

MonsoonCast estimates the **calibrated probability that tomorrow's rainfall is ≥ 50 mm** in each
0.25° cell of the Central India Core Monsoon Zone (18–25°N, 73–82°E; 1,073 cells) during the
June–September monsoon. It is a B.Tech (AI & DS) project, built to be small enough to explain line by line.

Every number in this README comes from **real observations**: IMD 0.25° gridded daily rainfall
(2001–2025) and, for one experiment, ERA5 reanalysis. Nothing in the project generates or substitutes
data: if the dataset folder is missing, the pipeline stops with a clear error.

> **Note on the 50 mm threshold.** IMD categories are *rather heavy* 35.6–64.4 mm, *heavy* 64.5–115.5 mm,
> *very heavy* 115.6–204.4 mm. 50 mm is a common research threshold, **not** IMD "heavy rain".
> Results for 64.5 mm and 115.6 mm are in `reports/sensitivity.md`.

## Headline results (test years 2020–2025, used once)

778,998 cell-days on 726 issue days; event base rate 3.4%. Brackets are 95% CIs from a spatial-date block
bootstrap (500 resamples, 5-day blocks, all cells of a day resampled together).

| Forecast | BSS vs climatology | PR-AUC | ROC-AUC | CSI | ECE |
|---|---|---|---|---|---|
| Smoothed climatology | 0 (reference) | 0.082 | 0.663 | 0.072 | 0.0037 |
| Persistence (today ≥ 50 mm) | 0.024 [0.012, 0.035] | 0.082 | 0.605 | 0.134 | 0.0035 |
| **A: ensemble, IMD rainfall only** | **0.089 [0.072, 0.105]** | **0.228 [0.193, 0.263]** | 0.819 | 0.165 [0.144, 0.185] | 0.0025 |
| B: ensemble, IMD + ERA5 (diagnostic) | 0.100 [0.080, 0.119] | 0.244 [0.204, 0.284] | 0.840 | 0.172 [0.149, 0.196] | 0.0013 |
| B − A (paired) | +0.011 [0.006, 0.015] | +0.016 [0.008, 0.023] | | +0.008 [0.001, 0.014] | |

What this means in plain terms:

1. **The skill is real but modest.** The ensemble beats smoothed climatology by about 9% in Brier score,
   and it is positive in every test year (per-year BSS 0.06–0.11). At its best threshold it still
   misses about 70% of events (POD 0.31) and about 74% of its warnings are false alarms.
2. **The probabilities are well calibrated.** Calibration is fitted on 2017–2019 only. Reliability curves
   follow the diagonal (ECE < 0.003), so "15%" means about 15%.
3. **Most of the skill is spatial context plus seasonality.** The top predictors are the cell's
   climatological event frequency, mean rain over the surrounding 5×5 cells and the domain-mean rain,
   ahead of the cell's own rain today.
4. **ERA5 adds a small, significant gain.** This is a *retrospective reanalysis diagnostic*: ERA5 is
   produced days after real time, so B shows what large-scale fields could add, not an operational forecast.

Full tables (all models, uncalibrated members, B − A, per year, quantile coverage, sanity checks):
[`reports/results.md`](reports/results.md). Rolling-origin, threshold and lead-time sensitivity:
[`reports/sensitivity.md`](reports/sensitivity.md).

![skill scores](reports/figures/skill_scores.png)

### Robustness ([`reports/sensitivity.md`](reports/sensitivity.md))

- **Rolling origin** (train 2001..Y−4, calibrate Y−3..Y−1, test one year Y):
  - Experiment A: ensemble BSS is positive in 8 of 8 years, 2018–2025 (mean 0.086, range 0.059–0.111).
  - Experiment B: positive in all 7 years run, 2018–2024 (mean 0.103). The 2025 origin was not run because of the time limit.
- **Event definition (Experiment A)** — ensemble BSS by threshold:

  | Threshold | Ensemble BSS |
  |---|---|
  | ≥ 50 mm | 0.089 |
  | ≥ 64.5 mm (IMD heavy) | 0.082 |
  | ≥ 115.6 mm (IMD very heavy, 0.4% of cell-days) | 0.050 |
  | per-cell 95th percentile | 0.070 |

- **Lead time (Experiment A)** — ensemble BSS by lead:

  | Lead | Ensemble BSS |
  |---|---|
  | 1 day | 0.089 |
  | 2 days | 0.025 |
  | 3 days | 0.013 |

  Rainfall history alone carries little information beyond tomorrow.

Status of each sensitivity run, and why some were not run, is in [`DECISIONS.md`](DECISIONS.md).

## Data

| Source | Used for | Access |
|---|---|---|
| IMD 0.25° gridded daily rainfall (Pai et al., 2014), 2001–2025 | predictors and target | IMD Pune NetCDF files, placed under `DataSet Monssoncast/` (not in git) |
| ERA5 (Hersbach et al., 2020): msl, tcwv, u850, v850, z500 | Experiment B only | Earthmover public Icechunk/Zarr copy via `scripts/download_era5.py` |

- The raw data are never committed. Set `MONSOONCAST_DATASET_ROOT` (see `.env.example`) or use the default
  folder `DataSet Monssoncast/` next to the repo.
- **Day convention.** The IMD value dated D is the 24 h ending 08:30 IST (03 UTC) on D. This was checked
  against ERA5 hourly precipitation: the correlation peaks (r = 0.97) for the window ending 03 UTC on D
  (`scripts/check_day_convention.py`).
- **Causality.** To forecast for day t+1, issued on day t: rain predictors use IMD dated ≤ t; ERA5 uses the
  UTC day t−1 mean (fully in the past at issue time). Tests enforce both rules.

## Method (short version; details in [`docs/methodology.md`](docs/methodology.md))

- **Splits:** train 2001–2016 · calibration 2017–2019 · test 2020–2025. They are non-overlapping and chronological.
- **Features (17 in A):**
  - rain today and on the previous 3 days;
  - 3/7/15-day sums and the 7-day max;
  - 3×3 and 5×5 neighbourhood mean/max, using a 2-cell buffer outside the box so edge cells see real data;
  - domain-mean rain today;
  - smoothed climatology (15-day window, train years only);
  - day-of-year sin/cos.
  - B adds the 6 ERA5 fields at the cell.
- **Models:**
  - logistic regression, random forest and XGBoost, with no class weights;
  - each member is calibrated on the calibration years (isotonic regression, or Platt scaling if there are fewer than 500 events);
  - ensemble = mean of the calibrated members;
  - the decision threshold maximises CSI on the calibration years.
- **Baselines:** smoothed climatology and persistence.
- **Uncertainty:**
  - spread across members;
  - XGBoost quantile regression for the 10/50/90% rain amounts, sorted so the quantiles never cross.
    The 10–90% interval covers 80% of wet days but only 18% of ≥ 50 mm days, so it underestimates extremes.
- **Evaluation:** Brier score, BSS, log-loss, ROC-AUC, PR-AUC, reliability/ECE, and POD/FAR/CSI/ETS,
  with block-bootstrap CIs and a shuffled-target sanity check (BSS < 0, AUC 0.50).

## Quick start

```bash
pip install -e ".[dev]"                      # add ",era5" to download ERA5
python scripts/run_experiment.py --experiment A   # about 13 min; writes artifacts/experiment_A/
python scripts/download_era5.py              # optional, about 110 MB, resumable
python scripts/run_experiment.py --experiment B
python scripts/make_report.py                # reports/results.md + figures
python scripts/sensitivity.py                # reports/sensitivity.md
python scripts/explain.py --experiment A     # SHAP summary
python scripts/build_serving.py              # artifacts/serving/ (used by API and app)

pytest                                       # unit tests; full_data tests skip without the data
python scripts/check_real.py                 # full_data tests on the real files (must pass)
ruff check src tests api app scripts
```

### Testing and releases

- **CI** (GitHub Actions) runs `ruff` and `pytest -m "not full_data"`: unit tests on small hand-written
  arrays defined inside the test files, plus API and app tests on the committed serving files. CI has no
  IMD data, because IMD data are not redistributed (see [`data/README.md`](data/README.md)).
- **Tests that need the real IMD/ERA5 files** are marked `@pytest.mark.full_data`. Before each release
  I run `python scripts/check_real.py`. Unlike plain `pytest`, it fails instead of skipping when the
  dataset is missing.

Configuration lives in two files: `configs/data.yaml` (paths, domain, splits, target) and
`configs/experiment.yaml` (features, model hyperparameters, calibration, evaluation, experiments A/B).

## App and API

Both read only `artifacts/serving/`, which is committed and built from the real-data runs by
`scripts/build_serving.py` (every file is under 10 MB). Each shows its provenance: data source,
experiment, splits and training date. The files hold forecasts, model parameters and scores only;
observed IMD rainfall is never published. If the serving files are missing, the app stops with an
error and the API returns 503. Neither generates data.

- **Streamlit** ([live](https://monsooncast-popwidywnbpu3rgwkn5skh.streamlit.app/), or locally with
  `streamlit run app/streamlit_app.py`):
  - forecast explorer: probability, climatology and member-spread maps for any test day;
  - A vs B comparison;
  - reliability and uncertainty.
- **FastAPI** ([live docs](https://monsooncast-api.onrender.com/docs), or locally with `uvicorn api.main:app`):
  - `GET /health` returns the status and provenance;
  - `POST /predict` takes feature dicts. `rain_d0` is required. Missing features are filled with training
    medians, and the response lists which ones were filled. Unknown features and impossible values return 422.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"samples": [{"rain_d0": 80, "nbr5_mean": 40, "rain_sum3d": 120}]}'
```

## Repository layout

```
configs/        data.yaml, experiment.yaml
src/monsooncast config.py, data/ (imd, era5), features.py, models.py, metrics.py, pipeline.py
scripts/        run_experiment, download_era5, check_day_convention, make_report, sensitivity, explain, build_serving
api/  app/      FastAPI service and Streamlit app
tests/          unit tests on hand-written arrays + @pytest.mark.full_data tests on the real files
reports/        results.md/json, sensitivity.md/json, figures/
docs/           methodology, limitations, data dictionary
```

## Limitations

See [`docs/limitations.md`](docs/limitations.md). In short:
- next-day skill from rainfall history alone is limited;
- 0.25° cells smooth out convective extremes;
- the test period is only 6 seasons;
- the rain-amount intervals under-cover extreme days;
- Experiment B is not real-time.

## Credits and citation

- IMD gridded rainfall: Pai, D. S. et al. (2014), *MAUSAM* 65(1), 1–18.
- ERA5: Hersbach, H. et al. (2020), *Q. J. R. Meteorol. Soc.* 146, 1999–2049. It contains modified
  Copernicus Climate Change Service information. Access is via the Earthmover public ERA5 Icechunk store;
  the Planette ERA5 Zarr archive was evaluated as an alternative.

See [`CITATION.cff`](CITATION.cff) to cite this software. MIT licence.
