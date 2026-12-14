"""Feature table for next-day extreme-rainfall probability (vectorised over the whole cube).

One row = (issue day t, grid cell). Everything is computed with numpy on the (time, lat, lon)
cube -- no Python loop over cells.

Causality (IMD value on D = 24 h ending 08:30 IST on D; forecast issued 08:30 IST on t):
- rainfall predictors use IMD values dated <= t (already observed at issue time);
- target = IMD value dated t + lead_days (a later, non-overlapping 24 h window);
- climatology predictors come from TRAINING years only and depend only on the calendar date;
- ERA5 predictors (Experiment B) use UTC day t-1 (see monsooncast.data.era5).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import maximum_filter, uniform_filter

from monsooncast.config import DataConfig, FeatureConfig

logger = logging.getLogger(__name__)

META_COLUMNS = ["date", "target_date", "year", "lat", "lon", "event_threshold", "target_rain", "target_event"]


def month_day(dates: pd.DatetimeIndex) -> np.ndarray:
    """Calendar key month*100 + day (e.g. 715 = 15 July). Aligns leap and non-leap years."""
    return (dates.month * 100 + dates.day).to_numpy()


class SmoothedClimatology:
    """Per-cell climatology keyed by month-day, pooled over training years with a +/- window.

    For each training year we take a centred (2h+1)-day running mean of daily rain (and of the
    event indicator rain >= threshold), then average across years for each month-day. With
    16 years and h = 7 this pools 240 days per cell and calendar day.
    """

    def __init__(self, half_window_days: int = 7, threshold_mm: float | np.ndarray = 50.0):
        self.half_window_days = half_window_days
        self.threshold_mm = threshold_mm
        self.keys: np.ndarray | None = None  # sorted month-day keys
        self.rain_mean: np.ndarray | None = None  # (n_keys, lat, lon)
        self.event_freq: np.ndarray | None = None
        self.lat: np.ndarray | None = None
        self.lon: np.ndarray | None = None
        self.years: list[int] = []

    def fit(self, rain_box: xr.DataArray, years: list[int]) -> SmoothedClimatology:
        window = 2 * self.half_window_days + 1
        rain_sums, event_sums, counts = {}, {}, {}
        for year in years:
            yr = rain_box.sel(time=rain_box["time"].dt.year == year)
            if yr.sizes["time"] == 0:
                raise ValueError(f"Climatology: no data for training year {year}")
            smooth_rain = yr.rolling(time=window, center=True, min_periods=1).mean().values
            smooth_event = (yr >= self.threshold_mm).astype(np.float32).rolling(time=window, center=True, min_periods=1).mean().values
            for i, key in enumerate(month_day(pd.DatetimeIndex(yr["time"].values))):
                rain_sums[key] = rain_sums.get(key, 0.0) + smooth_rain[i]
                event_sums[key] = event_sums.get(key, 0.0) + smooth_event[i]
                counts[key] = counts.get(key, 0) + 1
        self.keys = np.array(sorted(counts))
        self.rain_mean = np.stack([rain_sums[k] / counts[k] for k in self.keys]).astype(np.float32)
        self.event_freq = np.stack([event_sums[k] / counts[k] for k in self.keys]).astype(np.float32)
        self.lat, self.lon = rain_box["lat"].values, rain_box["lon"].values
        self.years = list(years)
        return self

    def _key_index(self, keys: np.ndarray) -> np.ndarray:
        if self.keys is None:
            raise RuntimeError("Climatology is not fitted.")
        idx = np.searchsorted(self.keys, keys)
        idx = np.clip(idx, 0, len(self.keys) - 1)
        if not np.array_equal(self.keys[idx], keys):
            raise KeyError("Month-day not present in the training climatology.")
        return idx

    def lookup(self, dates: pd.DatetimeIndex, field: str = "event_freq") -> np.ndarray:
        """(len(dates), lat, lon) climatology for the given calendar dates."""
        return getattr(self, field)[self._key_index(month_day(dates))]


def _trailing(cube: np.ndarray, t_idx: np.ndarray, w: int, how: str) -> np.ndarray:
    """Trailing w-day sum or max over days t-w+1 .. t (inclusive), evaluated at issue days t_idx."""
    if t_idx.min() - (w - 1) < 0:
        raise ValueError(f"Not enough history before the first issue day for a {w}-day window.")
    window = np.stack([cube[t_idx - k] for k in range(w)])
    return window.sum(axis=0) if how == "sum" else window.max(axis=0)


def _neighbourhood(frames: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """NaN-aware size x size mean and max on (time, lat, lon) frames (sea cells ignored)."""
    valid = ~np.isnan(frames)
    filled = np.where(valid, frames, 0.0).astype(np.float32)
    total = uniform_filter(filled, size=(1, size, size), mode="constant", cval=0.0)
    count = uniform_filter(valid.astype(np.float32), size=(1, size, size), mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)
    mx = maximum_filter(np.where(valid, frames, -np.inf), size=(1, size, size), mode="constant", cval=-np.inf)
    return mean.astype(np.float32), np.where(np.isfinite(mx), mx, np.nan).astype(np.float32)


def build_features(
    rain: xr.DataArray,
    data_cfg: DataConfig,
    feat_cfg: FeatureConfig,
    climatology: SmoothedClimatology,
    era5: xr.Dataset | None = None,
    years: list[int] | None = None,
    event_threshold: float | np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the feature table from the BUFFERED rainfall cube.

    `rain` must be daily and gap-free; the box is cut out only after neighbourhood
    statistics are computed, so edge cells see their real neighbours.
    """
    times = pd.DatetimeIndex(rain["time"].values)
    if not times.equals(pd.date_range(times[0], times[-1], freq="D")):
        raise ValueError("Rainfall time axis must be continuous daily.")
    lead = data_cfg.target.lead_days
    d = data_cfg.domain
    lat_all, lon_all = rain["lat"].values, rain["lon"].values
    ilat = np.where((lat_all >= d.lat_min - 1e-6) & (lat_all <= d.lat_max + 1e-6))[0]
    ilon = np.where((lon_all >= d.lon_min - 1e-6) & (lon_all <= d.lon_max + 1e-6))[0]
    lat_s, lon_s = slice(ilat[0], ilat[-1] + 1), slice(ilon[0], ilon[-1] + 1)
    lats, lons = lat_all[lat_s], lon_all[lon_s]
    half = max(feat_cfg.spatial_windows, default=1) // 2
    if ilat[0] < half or ilon[0] < half or len(lat_all) - ilat[-1] - 1 < half or len(lon_all) - ilon[-1] - 1 < half:
        raise ValueError("Buffer too small for the requested spatial windows (increase domain.buffer_cells).")

    cube_buf = rain.values.astype(np.float32)
    cube = cube_buf[:, lat_s, lon_s]  # study box only

    # Issue days: t and t + lead both inside the season (same year by construction for JJAS).
    target_times = times + pd.Timedelta(days=lead)
    keep = times.month.isin(data_cfg.season_months) & target_times.month.isin(data_cfg.season_months)
    if years is not None:
        keep &= times.year.isin(years)
    t_idx = np.where(keep)[0]
    t_idx = t_idx[t_idx + lead < len(times)]
    if len(t_idx) == 0:
        raise ValueError("No issue days selected.")
    issue, target = times[t_idx], times[t_idx + lead]

    cols: dict[str, np.ndarray] = {"rain_d0": cube[t_idx]}
    for k in feat_cfg.lags:
        cols[f"rain_d{k}"] = cube[t_idx - k]
    for w in feat_cfg.rolling_sums:
        cols[f"rain_sum{w}d"] = _trailing(cube, t_idx, w, "sum")
    for w in feat_cfg.rolling_max:
        cols[f"rain_max{w}d"] = _trailing(cube, t_idx, w, "max")
    frames = cube_buf[t_idx]
    for size in feat_cfg.spatial_windows:
        mean, mx = _neighbourhood(frames, size)
        cols[f"nbr{size}_mean"] = mean[:, lat_s, lon_s]
        cols[f"nbr{size}_max"] = mx[:, lat_s, lon_s]
    box_mean = cube[t_idx].mean(axis=(1, 2))
    cols["box_mean_d0"] = np.broadcast_to(box_mean[:, None, None], cube[t_idx].shape)
    cols["clim_rain"] = climatology.lookup(target, "rain_mean")
    cols["clim_event_freq"] = climatology.lookup(target, "event_freq")
    doy = target.dayofyear.to_numpy()
    shape = cube[t_idx].shape
    cols["doy_sin"] = np.broadcast_to(np.sin(2 * np.pi * doy / 365.25)[:, None, None], shape)
    cols["doy_cos"] = np.broadcast_to(np.cos(2 * np.pi * doy / 365.25)[:, None, None], shape)

    if feat_cfg.use_era5:
        if era5 is None:
            raise ValueError("features.use_era5 is true but no ERA5 data were given.")
        from monsooncast.data.era5 import align_era5_to_issue_dates

        aligned = align_era5_to_issue_dates(era5, issue, lats, lons)
        source_dates = pd.DatetimeIndex(aligned.pop("era5_source_date"))
        if not (source_dates < issue).all():
            raise AssertionError("ERA5 causality violated: source date must be before the issue date.")
        cols.update(aligned)

    n_t, n_lat, n_lon = shape
    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    df = pd.DataFrame(
        {
            "date": np.repeat(issue.values, n_lat * n_lon),
            "target_date": np.repeat(target.values, n_lat * n_lon),
            "year": np.repeat(issue.year.to_numpy(), n_lat * n_lon).astype(np.int16),
            "lat": np.tile(grid_lat.ravel(), n_t).astype(np.float32),
            "lon": np.tile(grid_lon.ravel(), n_t).astype(np.float32),
        }
    )
    for name, arr in cols.items():
        df[name] = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    # Event threshold: one value (default 50 mm) or a (lat, lon) grid (per-cell percentile).
    thr = np.broadcast_to(
        np.asarray(data_cfg.target.threshold_mm if event_threshold is None else event_threshold, np.float32), (n_lat, n_lon)
    )
    target_rain = cube[t_idx + lead].reshape(-1)
    df["event_threshold"] = np.tile(thr.ravel(), n_t)
    df["target_rain"] = target_rain.astype(np.float32)
    df["target_event"] = (target_rain >= df["event_threshold"].to_numpy()).astype(np.int8)

    feature_cols = feature_columns(df)
    if df[feature_cols].isna().any().any():
        bad = df[feature_cols].columns[df[feature_cols].isna().any()].tolist()
        raise ValueError(f"Missing values in features {bad} (never filled with zeros).")
    logger.info(f"Feature table: {len(df):,} rows x {len(feature_cols)} features")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]
