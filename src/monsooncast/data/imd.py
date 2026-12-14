"""IMD 0.25 deg daily gridded rainfall: load, validate and cut the study box (+ buffer).

Day convention (IMD; Pai et al., 2014): the value labelled date D is the rainfall accumulated in
the 24 h ending 08:30 IST (03:00 UTC) on D. See docs/methodology.md.

Missing values (-999 / NaN / negative) are kept as NaN -- never turned into 0.
"""

from __future__ import annotations

import calendar
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from monsooncast.config import DataConfig

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when the raw data fail an integrity check."""


def _standardise(ds: xr.Dataset) -> xr.DataArray:
    """Return the rainfall variable as DataArray(time, lat, lon) with ascending coordinates."""
    rename = {}
    for name in list(ds.coords) + list(ds.dims):
        low = str(name).lower()
        if low in ("latitude", "lat") and name != "lat":
            rename[name] = "lat"
        elif low in ("longitude", "lon") and name != "lon":
            rename[name] = "lon"
        elif low in ("time", "date") and name != "time":
            rename[name] = "time"
    ds = ds.rename(rename)
    candidates = [v for v in ds.data_vars if any(k in v.lower() for k in ("rain", "rf", "precip"))]
    if len(candidates) != 1:
        raise DataValidationError(f"Expected one rainfall variable, found {list(ds.data_vars)}")
    return ds[candidates[0]].transpose("time", "lat", "lon").sortby("lat").sortby("lon")


def load_imd_year(path: Path, fill_value: float = -999.0, bounds: tuple | None = None) -> xr.DataArray:
    """Load one yearly IMD file, optionally cut to (lat_min, lat_max, lon_min, lon_max)."""
    if not path.is_file():
        raise FileNotFoundError(f"IMD file not found: {path}")
    with xr.open_dataset(path) as ds:
        rain = _standardise(ds)
        if bounds is not None:
            lat_min, lat_max, lon_min, lon_max = bounds
            rain = rain.sel(lat=slice(lat_min - 1e-6, lat_max + 1e-6), lon=slice(lon_min - 1e-6, lon_max + 1e-6))
        rain = rain.load().astype(np.float32)
    values = rain.values
    values[np.isclose(values, fill_value)] = np.nan
    values[values < 0] = np.nan  # undocumented negative flags -> missing, never 0
    rain.values = values
    rain.name = "rain"
    rain.attrs = {"units": "mm/day", "source_file": path.name}
    return rain


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_imd(cfg: DataConfig, years: list[int], dataset_root: str | Path | None = None) -> tuple[xr.DataArray, list[dict[str, Any]]]:
    """Load the buffered study box for the given years and return (rain, file manifest).

    Raises if a file is missing, a year has the wrong number of days, the grid changes
    between years, or any cell INSIDE the study box has missing data.
    """
    imd_dir = cfg.resolve_imd_dir(dataset_root)
    if not imd_dir.is_dir():
        raise FileNotFoundError(
            f"IMD directory not found: {imd_dir}. Set MONSOONCAST_DATASET_ROOT to the folder that "
            "contains IMD/RF25_ind{year}_rfp25.nc. MonsoonCast never generates or substitutes data."
        )
    d = cfg.domain
    pad = d.buffer_cells * d.resolution
    bounds = (d.lat_min - pad, d.lat_max + pad, d.lon_min - pad, d.lon_max + pad)

    parts, manifest = [], []
    for year in sorted(years):
        path = imd_dir / cfg.imd.filename_template.format(year=year)
        rain = load_imd_year(path, cfg.imd.fill_value, bounds)
        times = pd.DatetimeIndex(rain["time"].values)
        expected = 366 if calendar.isleap(year) else 365
        if len(times) != expected or not (times.year == year).all() or not times.is_monotonic_increasing:
            raise DataValidationError(f"{path.name}: {len(times)} days (expected {expected}) or bad time axis")
        if parts and not (
            np.allclose(rain["lat"], parts[0]["lat"]) and np.allclose(rain["lon"], parts[0]["lon"])
        ):
            raise DataValidationError(f"{path.name}: grid differs from {parts[0].attrs['source_file']}")
        manifest.append({"file": path.name, "year": year, "sha256": sha256(path), "n_days": len(times)})
        parts.append(rain)

    rain = xr.concat(parts, dim="time")
    box = box_view(rain, cfg)
    n_nan = int(np.isnan(box.values).sum())
    if n_nan:
        raise DataValidationError(f"{n_nan} missing values inside the study box; refusing to continue.")
    expected_shape = (
        int(round((d.lat_max - d.lat_min) / d.resolution)) + 1,
        int(round((d.lon_max - d.lon_min) / d.resolution)) + 1,
    )
    if box.shape[1:] != expected_shape:
        raise DataValidationError(f"Study box grid {box.shape[1:]} != expected {expected_shape}")
    rain.attrs.update({"source": "IMD observed 0.25 deg daily gridded rainfall", "units": "mm/day"})
    logger.info(f"Loaded IMD {years[0]}-{years[-1]}: buffered grid {rain.shape}, box {box.shape[1:]}")
    return rain, manifest


def box_view(rain: xr.DataArray, cfg: DataConfig) -> xr.DataArray:
    """Cut a (buffered) rainfall array to the study box itself."""
    d = cfg.domain
    return rain.sel(lat=slice(d.lat_min - 1e-6, d.lat_max + 1e-6), lon=slice(d.lon_min - 1e-6, d.lon_max + 1e-6))


def coverage_summary(rain: xr.DataArray, cfg: DataConfig, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """Small JSON-able audit of the loaded data (for reports/data_coverage.md)."""
    box = box_view(rain, cfg)
    times = pd.DatetimeIndex(rain["time"].values)
    full = pd.date_range(times.min(), times.max(), freq="D")
    season = box.sel(time=box["time"].dt.month.isin(cfg.season_months)).values
    return {
        "source": "IMD observed 0.25 deg daily gridded rainfall (Pai et al., 2014)",
        "years": [int(times.year.min()), int(times.year.max())],
        "n_files": len(manifest),
        "n_days": len(times),
        "missing_dates": int(len(full.difference(times))),
        "duplicate_dates": int(times.duplicated().sum()),
        "box_grid": [int(box.sizes["lat"]), int(box.sizes["lon"])],
        "box_cells": int(box.sizes["lat"] * box.sizes["lon"]),
        "box_missing_values": int(np.isnan(box.values).sum()),
        "buffer_grid": [int(rain.sizes["lat"]), int(rain.sizes["lon"])],
        "buffer_all_nan_cells": int(np.isnan(rain.values).all(axis=0).sum()),
        "box_max_mm": round(float(np.nanmax(box.values)), 1),
        "jjas_mean_mm_per_day": round(float(np.nanmean(season)), 2),
        "jjas_fraction_ge_threshold": round(float(np.mean(season >= cfg.target.threshold_mm)), 4),
    }
