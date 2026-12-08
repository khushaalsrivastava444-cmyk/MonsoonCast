"""Tiny synthetic IMD-like files -- ONLY a test/CI fixture, never used for results.

Writes yearly NetCDF files that mimic the real IMD layout (RAINFALL, TIME, LATITUDE,
LONGITUDE, -999 fill) on a small grid, so the full pipeline can be tested without real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def write_synthetic_imd(
    imd_dir: str | Path,
    years: list[int],
    lat_range: tuple[float, float] = (19.5, 21.5),
    lon_range: tuple[float, float] = (74.5, 76.5),
    seed: int = 0,
) -> Path:
    """Create RF25_ind{year}_rfp25.nc files with seasonal, persistent, spatially smooth rain."""
    rng = np.random.default_rng(seed)
    imd_dir = Path(imd_dir)
    imd_dir.mkdir(parents=True, exist_ok=True)
    lats = np.arange(lat_range[0], lat_range[1] + 1e-6, 0.25)
    lons = np.arange(lon_range[0], lon_range[1] + 1e-6, 0.25)
    for year in years:
        times = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
        doy = times.dayofyear.to_numpy()
        season = np.exp(-((doy - 200) ** 2) / (2 * 35.0**2))  # monsoon peak in July
        regime = np.zeros(len(times))
        for t in range(1, len(times)):  # AR(1) "active/break" regime -> day-to-day persistence
            regime[t] = 0.8 * regime[t - 1] + rng.normal(0, 0.6)
        scale = 4 + 30 * season * np.exp(regime)
        base = rng.gamma(0.8, 1.0, size=(len(times), len(lats), len(lons)))
        wet = rng.random(base.shape) < (0.2 + 0.6 * season)[:, None, None]
        rain = (base * scale[:, None, None] * wet).astype(np.float32)
        rain[:, 0, 0] = -999.0  # a "sea" cell in the buffer, like the real data
        ds = xr.Dataset(
            {"RAINFALL": (("TIME", "LATITUDE", "LONGITUDE"), rain)},
            coords={"TIME": times, "LATITUDE": lats, "LONGITUDE": lons},
            attrs={"is_synthetic": 1, "note": "TEST FIXTURE ONLY - NOT REAL DATA"},
        )
        ds.to_netcdf(imd_dir / f"RF25_ind{year}_rfp25.nc")
    return imd_dir
