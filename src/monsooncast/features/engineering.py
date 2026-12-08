"""Feature engineering pipeline for extreme monsoon rainfall prediction.

Strict Causality Rules:
- All features generated for prediction issue day t use ONLY data available up to day t.
- Rolling windows explicitly look backward (e.g. t, t-1, ... t-w+1).
- Target is the rainfall or event on day t + lead_days (default t+1).
- Training climatology is estimated strictly on the training partition years.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import maximum_filter, uniform_filter

from monsooncast.config import FeatureConfig

logger = logging.getLogger(__name__)


def compute_training_climatology(train_ds: xr.Dataset, var_name: str = "rain") -> xr.DataArray:
    """Compute empirical daily climatology by (DOY, lat, lon) exclusively on training years."""
    rain = train_ds[var_name]
    # Group by day of year
    climatology = rain.groupby("time.dayofyear").mean(dim="time", skipna=True)
    climatology.attrs["description"] = "Daily mean rainfall computed strictly on training years"
    return climatology


def compute_spatial_neighborhood_features(
    ds: xr.Dataset, var_name: str = "rain"
) -> tuple[xr.DataArray, xr.DataArray]:
    """Compute 3x3 local neighborhood mean and max on the 2D spatial grid for each day.

    Captures organized mesoscale convective systems passing across adjacent grid cells.
    """
    rain = ds[var_name].values  # shape: (time, lat, lon)
    n_time, n_lat, n_lon = rain.shape

    mean_feat = np.empty_like(rain)
    max_feat = np.empty_like(rain)

    for t in range(n_time):
        frame = rain[t]
        # Treat NaNs as 0 for neighborhood filter, then mask back
        nan_mask = np.isnan(frame)
        frame_clean = np.where(nan_mask, 0.0, frame)

        # 3x3 spatial filter
        spatial_mean = uniform_filter(frame_clean, size=3, mode="reflect")
        spatial_max = maximum_filter(frame_clean, size=3, mode="reflect")

        mean_feat[t] = np.where(nan_mask, np.nan, spatial_mean)
        max_feat[t] = np.where(nan_mask, np.nan, spatial_max)

    da_mean = xr.DataArray(mean_feat, coords=ds[var_name].coords, dims=ds[var_name].dims)
    da_max = xr.DataArray(max_feat, coords=ds[var_name].coords, dims=ds[var_name].dims)
    return da_mean, da_max


def compute_lagged_features(
    series: pd.Series, lags: list[int] = [1, 2, 3, 7], group_col: pd.Series | None = None
) -> pd.DataFrame:
    """Compute backward-shifted lags for a 1D time series at a single grid cell.

    If group_col is provided (e.g. series.index.year), shifts are strictly confined within
    each group to prevent temporal boundary leakage across non-contiguous seasons.
    """
    lag_dict = {}
    if group_col is not None:
        grouped = series.groupby(group_col)
        for lag in lags:
            lag_dict[f"rain_lag{lag}"] = grouped.shift(lag)
    else:
        for lag in lags:
            lag_dict[f"rain_lag{lag}"] = series.shift(lag)
    return pd.DataFrame(lag_dict, index=series.index)


def compute_rolling_features(
    series: pd.Series,
    rolling_sums: list[int] = [3, 7],
    rolling_max: list[int] = [7],
    rolling_mean: list[int] = [7],
    group_col: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute backward-looking rolling statistics on a 1D rainfall series.

    Uses min_periods=1 to allow graceful handling of early-season boundary.
    All rolling windows include the current day observation R(t) and past days.
    If group_col is provided, rolling windows do not bleed across season boundaries.
    """
    roll_dict = {}
    if group_col is not None:
        grouped = series.groupby(group_col)
        for w in rolling_sums:
            roll_dict[f"rain_roll_sum{w}"] = grouped.transform(
                lambda s: s.rolling(window=w, min_periods=1).sum()
            )
        for w in rolling_max:
            roll_dict[f"rain_roll_max{w}"] = grouped.transform(
                lambda s: s.rolling(window=w, min_periods=1).max()
            )
        for w in rolling_mean:
            roll_dict[f"rain_roll_mean{w}"] = grouped.transform(
                lambda s: s.rolling(window=w, min_periods=1).mean()
            )
    else:
        for w in rolling_sums:
            roll_dict[f"rain_roll_sum{w}"] = series.rolling(window=w, min_periods=1).sum()
        for w in rolling_max:
            roll_dict[f"rain_roll_max{w}"] = series.rolling(window=w, min_periods=1).max()
        for w in rolling_mean:
            roll_dict[f"rain_roll_mean{w}"] = series.rolling(window=w, min_periods=1).mean()
    return pd.DataFrame(roll_dict, index=series.index)


def build_tabular_feature_dataset(
    ds: xr.Dataset,
    train_climatology: xr.DataArray | None = None,
    era5_ds: xr.Dataset | None = None,
    threshold: float = 50.0,
    lead_days: int = 1,
    feature_config: FeatureConfig | None = None,
    var_name: str = "rain",
    monsoon_months: list[int] | None = [6, 7, 8, 9],
    target_within_season_only: bool = True,
    missing_predictor_policy: str = "drop",
) -> pd.DataFrame:
    """Transform 3D spatio-temporal xarray dataset into tabular ML features and aligned targets.

    Causally Strict Design:
    - Features (lags, rolling windows) are computed per continuous year block to prevent cross-year leakage.
    - Each row records exact 'issue_date' and 'target_valid_date'.
    - Missing rainfall or ERA5 predictor observations are NEVER converted to 0.0;
      rows with missing predictors are dropped ('drop') or raise an error ('raise').
    - If target_within_season_only is True, samples are filtered so BOTH issue_date and
      target_valid_date strictly reside within the monsoon season (e.g. JJAS), completely
      preventing season boundary jumps (e.g. Sept 30 predicting June 1 of next year).
    """
    cfg = feature_config or FeatureConfig()

    # Compute spatial neighborhood features if requested
    if cfg.include_spatial_neighbors:
        spat_mean_da, spat_max_da = compute_spatial_neighborhood_features(ds, var_name=var_name)
        spat_mean_cube = spat_mean_da.transpose("time", "lat", "lon").values
        spat_max_cube = spat_max_da.transpose("time", "lat", "lon").values
    else:
        spat_mean_cube = None
        spat_max_cube = None

    ds_ordered = ds.transpose("time", "lat", "lon")
    times = pd.to_datetime(ds_ordered["time"].values)
    lats = ds_ordered["lat"].values
    lons = ds_ordered["lon"].values
    rain_cube = ds_ordered[var_name].values

    # Align ERA5 variables once across time and space before looping over grid cells
    era5_vars: list[str] = []
    era5_cubes: dict[str, np.ndarray] = {}
    if era5_ds is not None:
        era5_vars = [v for v in ["msl", "tcwv", "u850", "v850", "z500"] if v in era5_ds]
        if era5_vars:
            era5_aligned = (
                era5_ds[era5_vars]
                .sel(lat=lats, lon=lons, method="nearest")
                .reindex(time=times)
                .transpose("time", "lat", "lon")
            )
            for v in era5_vars:
                era5_cubes[v] = era5_aligned[v].values

    # Pre-align climatology onto (lat, lon) grid
    clim_aligned = None
    clim_doys = None
    if cfg.include_climatology and train_climatology is not None:
        clim_aligned = train_climatology.sel(lat=lats, lon=lons, method="nearest").values  # (doy, lat, lon)
        clim_doys = train_climatology["dayofyear"].values

    group_year = pd.Series(times.year, index=times)
    doy_arr = times.dayofyear.values
    year_arr = times.year.values
    month_arr = times.month.values
    doy_sin_arr = np.sin(2.0 * np.pi * doy_arr / 365.25)
    doy_cos_arr = np.cos(2.0 * np.pi * doy_arr / 365.25)
    target_valid_dates = times + pd.Timedelta(days=lead_days)

    if monsoon_months is not None:
        if target_within_season_only:
            season_mask = (
                pd.Series(month_arr).isin(monsoon_months).values
                & pd.Series(target_valid_dates.month).isin(monsoon_months).values
            )
        else:
            season_mask = pd.Series(month_arr).isin(monsoon_months).values
    else:
        season_mask = np.ones(len(times), dtype=bool)

    records: list[pd.DataFrame] = []

    for i_lat, lat_val in enumerate(lats):
        for i_lon, lon_val in enumerate(lons):
            rain_vals = rain_cube[:, i_lat, i_lon]
            if np.all(np.isnan(rain_vals)):
                continue

            rain_1d = pd.Series(rain_vals, index=times)
            df_lags = compute_lagged_features(rain_1d, lags=cfg.lags, group_col=group_year)
            df_rolls = compute_rolling_features(
                rain_1d,
                rolling_sums=cfg.rolling_sums,
                rolling_max=cfg.rolling_max,
                rolling_mean=cfg.rolling_mean,
                group_col=group_year,
            )

            target_amount = rain_1d.groupby(group_year).shift(-lead_days).values
            target_event = np.where(
                np.isnan(target_amount), np.nan, (target_amount >= threshold).astype(float)
            )

            cell_dict: dict[str, Any] = {
                "time": times[season_mask],
                "lat": np.full(int(np.sum(season_mask)), float(lat_val)),
                "lon": np.full(int(np.sum(season_mask)), float(lon_val)),
                "year": year_arr[season_mask],
                "month": month_arr[season_mask],
                "doy": doy_arr[season_mask],
                "issue_date": times[season_mask],
                "target_valid_date": target_valid_dates[season_mask],
                "rain_current": rain_vals[season_mask],
            }

            for col in df_lags.columns:
                cell_dict[col] = df_lags[col].values[season_mask]
            for col in df_rolls.columns:
                cell_dict[col] = df_rolls[col].values[season_mask]

            if spat_mean_cube is not None and spat_max_cube is not None:
                cell_dict["rain_spatial_mean3x3"] = spat_mean_cube[season_mask, i_lat, i_lon]
                cell_dict["rain_spatial_max3x3"] = spat_max_cube[season_mask, i_lat, i_lon]

            if cfg.include_climatology:
                if clim_aligned is not None and clim_doys is not None:
                    cell_clim = clim_aligned[:, i_lat, i_lon]
                    clim_map = {int(d): float(v) for d, v in zip(clim_doys, cell_clim)}
                    mapped_clim = pd.Series(doy_arr[season_mask]).map(clim_map).values
                    # Only fill rare unmatched leap DOY with cell's own historical mean
                    if np.isnan(mapped_clim).any():
                        cell_mean_fallback = float(np.nanmean(cell_clim)) if not np.all(np.isnan(cell_clim)) else np.nan
                        mapped_clim = np.where(np.isnan(mapped_clim), cell_mean_fallback, mapped_clim)
                    cell_dict["climatology_mean"] = mapped_clim
                else:
                    cell_dict["climatology_mean"] = np.zeros(int(np.sum(season_mask)), dtype=float)

            if cfg.include_cyclical_calendar:
                cell_dict["doy_sin"] = doy_sin_arr[season_mask]
                cell_dict["doy_cos"] = doy_cos_arr[season_mask]

            if era5_vars:
                for var in era5_vars:
                    cell_dict[f"era5_{var}"] = era5_cubes[var][season_mask, i_lat, i_lon]
                if "u850" in era5_vars and "v850" in era5_vars:
                    u_arr = cell_dict["era5_u850"]
                    v_arr = cell_dict["era5_v850"]
                    cell_dict["era5_wind_speed850"] = np.sqrt(u_arr**2 + v_arr**2)

            cell_dict["target_rainfall"] = target_amount[season_mask]
            cell_dict["target_event"] = target_event[season_mask]

            records.append(pd.DataFrame(cell_dict))

    if not records:
        raise ValueError("No valid grid cell records were extracted from the dataset.")

    full_df = pd.concat(records, axis=0, ignore_index=True)

    # Drop rows where target is NaN (e.g. end of season or missing target day)
    before_target_drop = len(full_df)
    full_df = full_df.dropna(subset=["target_rainfall", "target_event"]).reset_index(drop=True)
    target_dropped = before_target_drop - len(full_df)

    # Strictly preserve missing rainfall/ERA5 semantics: NEVER fill missing observations with 0.0
    meta_cols = {
        "time",
        "issue_date",
        "target_valid_date",
        "lat",
        "lon",
        "year",
        "month",
        "doy",
        "target_rainfall",
        "target_event",
    }
    predictor_cols = [c for c in full_df.columns if c not in meta_cols]

    missing_mask = full_df[predictor_cols].isna().any(axis=1)
    n_missing_rows = int(missing_mask.sum())
    if n_missing_rows > 0:
        if missing_predictor_policy == "raise":
            raise ValueError(
                f"Detected {n_missing_rows} rows with NaN predictor values (policy='raise')."
            )
        logger.warning(
            f"Dropping {n_missing_rows} row(s) with missing predictor observations (never converted to 0.0)."
        )
        full_df = full_df[~missing_mask].reset_index(drop=True)

    logger.info(
        f"Engineered tabular dataset: {len(full_df)} samples, {len(predictor_cols)} features "
        f"(dropped target_nan={target_dropped}, predictor_nan={n_missing_rows})."
    )
    return full_df
