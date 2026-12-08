"""ERA5 daily predictors (Experiment B): verification, loading and causal alignment.

Time convention
---------------
Files hold UTC-day means: the value on date D is the mean of the hourly analyses
00:00-23:00 UTC of D, i.e. it ends at 05:30 IST on D+1.

For a forecast issued on day t (IMD cutoff 08:30 IST on t, see docs/methodology.md),
we use ERA5 of UTC day t-1, which ends at 05:30 IST on day t -- before the cutoff.
UTC day t (ends 05:30 IST on t+1) is NEVER used: it overlaps the target window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ERA5_VARIABLES = ["msl", "tcwv", "u850", "v850", "wind850", "z500"]
# Plausible physical ranges over Central India in May-Oct (used only for verification).
PLAUSIBLE_RANGES = {
    "msl": (975.0, 1025.0),  # hPa
    "tcwv": (0.0, 90.0),  # kg m-2
    "u850": (-40.0, 45.0),  # m s-1
    "v850": (-40.0, 40.0),
    "wind850": (0.0, 60.0),
    "z500": (5600.0, 6000.0),  # gpm
}
ERA5_LAG_DAYS = 1  # issue day t uses ERA5 UTC day t - 1


def verify_era5_file(path: str | Path, year: int, months: list[int], lat: tuple, lon: tuple) -> None:
    """Raise ValueError if a saved yearly ERA5 file is incomplete or physically implausible."""
    with xr.open_dataset(path) as ds:
        missing = [v for v in ERA5_VARIABLES if v not in ds]
        if missing:
            raise ValueError(f"{path}: missing variables {missing}")
        times = pd.DatetimeIndex(ds["time"].values)
        start = pd.Timestamp(year=year, month=min(months), day=1)
        end = pd.Timestamp(year=year, month=max(months), day=1) + pd.offsets.MonthEnd(0)
        expected = pd.date_range(start, end, freq="D")
        if not times.equals(expected):
            raise ValueError(f"{path}: expected {len(expected)} daily steps {start.date()}..{end.date()}, got {len(times)}")
        n_lat = int(round((lat[1] - lat[0]) / 0.25)) + 1
        n_lon = int(round((lon[1] - lon[0]) / 0.25)) + 1
        if ds.sizes["lat"] != n_lat or ds.sizes["lon"] != n_lon:
            raise ValueError(f"{path}: grid {ds.sizes['lat']}x{ds.sizes['lon']} != expected {n_lat}x{n_lon}")
        for v, (lo, hi) in PLAUSIBLE_RANGES.items():
            arr = ds[v].values
            if np.isnan(arr).any():
                raise ValueError(f"{path}: {v} contains NaN")
            if arr.min() < lo or arr.max() > hi:
                raise ValueError(f"{path}: {v} range [{arr.min():.1f}, {arr.max():.1f}] outside [{lo}, {hi}]")


def load_era5(era5_dir: str | Path, years: list[int], filename_template: str) -> xr.Dataset:
    """Load yearly ERA5 files into one dataset (time, lat, lon). Raises if any year is missing."""
    era5_dir = Path(era5_dir)
    paths = [era5_dir / filename_template.format(year=y) for y in years]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} ERA5 file(s) in {era5_dir}: {missing[:5]}. "
            "Run `python scripts/download_era5.py` first (Experiment B needs real ERA5; there is no fallback)."
        )
    parts = [xr.load_dataset(p)[ERA5_VARIABLES] for p in paths]
    return xr.concat(parts, dim="time")


def align_era5_to_issue_dates(
    era5: xr.Dataset, issue_dates: pd.DatetimeIndex, lats: np.ndarray, lons: np.ndarray
) -> dict[str, np.ndarray]:
    """Return {"era5_<var>": array(time, lat, lon)} where row t holds ERA5 of UTC day t-1.

    The IMD and ERA5 grids are both regular 0.25 deg grids on the same nodes; we require an
    exact coordinate match (tolerance 1e-6 deg) rather than silently interpolating.
    """
    sub = era5.sel(lat=lats, lon=lons, method="nearest", tolerance=1e-6)
    source_dates = issue_dates - pd.Timedelta(days=ERA5_LAG_DAYS)
    times = pd.DatetimeIndex(sub["time"].values)
    missing = source_dates[~source_dates.isin(times)]
    if len(missing):
        raise ValueError(f"ERA5 missing for {len(missing)} source date(s), e.g. {[str(d.date()) for d in missing[:3]]}")
    sub = sub.sel(time=source_dates)
    out = {f"era5_{v}": sub[v].values.astype(np.float32) for v in ERA5_VARIABLES}
    out["era5_source_date"] = source_dates.values  # kept for the causality test
    return out
