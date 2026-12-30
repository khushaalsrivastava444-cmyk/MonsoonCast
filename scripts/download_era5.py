"""Download a small regional ERA5 subset (daily UTC means) for Experiment B.

Source: ECMWF ERA5 hourly reanalysis via Earthmover's public Icechunk archive
(s3://earthmover-icechunk-era5/icechunkV2, "temporal" groups, anonymous access).
The "temporal" layout stores ~1 year x 12x12 cells per chunk, so a regional subset
only downloads the chunks covering the region (much faster than global daily chunks).

For every year this writes one compressed float32 NetCDF:
    <dataset_root>/ERA5/era5_daily_{year}.nc
with variables msl (hPa), tcwv (kg m-2), u850, v850, wind850 (m s-1), z500 (gpm),
each the mean of the 24 hourly analyses of the UTC calendar day (00-23 UTC).

The script is resumable (years already saved and verified are skipped) and
verifies every file after writing.

Usage:
    python scripts/download_era5.py                      # all years in configs/data.yaml
    python scripts/download_era5.py --years 2001 2002
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from monsooncast.config import load_data_config
from monsooncast.data.era5 import ERA5_VARIABLES, verify_era5_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_era5")

STANDARD_GRAVITY = 9.80665  # m s-2, geopotential -> geopotential metres

# output name -> (icechunk group, source variable, pressure level or None)
SOURCES = {
    "msl": ("single/temporal", "msl", None),
    "tcwv": ("single/temporal", "tcwv", None),
    "u850": ("pressure/temporal", "u", 850.0),
    "v850": ("pressure/temporal", "v", 850.0),
    "z500": ("pressure/temporal", "z", 500.0),
}


def open_session(bucket: str, prefix: str, region: str):
    import icechunk

    storage = icechunk.s3_storage(bucket=bucket, prefix=prefix, region=region, anonymous=True)
    return icechunk.Repository.open(storage).readonly_session("main")


def fetch_variable(store, name: str, start: str, end: str, lat: tuple, lon: tuple) -> xr.DataArray:
    """Read one hourly variable for the region/period and reduce it to UTC daily means."""
    group, var, level = SOURCES[name]
    ds = xr.open_zarr(store, group=group, consolidated=False, chunks=None)
    da = ds[var]
    if level is not None:
        da = da.sel(pressure_level=level)
    # ERA5 latitude is descending (90 -> -90); longitude is 0..360 (region is in the eastern hemisphere).
    da = da.sel(
        valid_time=slice(start, end),
        latitude=slice(lat[1], lat[0]),
        longitude=slice(lon[0], lon[1]),
    ).load()
    hours_per_day = da["valid_time"].dt.floor("D").to_series().value_counts()
    if (hours_per_day != 24).any():
        bad = hours_per_day[hours_per_day != 24]
        raise ValueError(f"{name}: incomplete hourly coverage on {len(bad)} day(s), e.g. {bad.index[:3].tolist()}")
    daily = da.resample(valid_time="1D").mean()
    daily = daily.drop_vars([c for c in daily.coords if c not in ("valid_time", "latitude", "longitude")])
    daily = daily.rename({"valid_time": "time", "latitude": "lat", "longitude": "lon"}).sortby("lat")
    return daily.astype(np.float32)


def convert_units(ds: xr.Dataset) -> xr.Dataset:
    ds["msl"] = ds["msl"] / np.float32(100.0)  # Pa -> hPa
    ds["z500"] = ds["z500"] / np.float32(STANDARD_GRAVITY)  # m2 s-2 -> gpm
    ds["wind850"] = np.hypot(ds["u850"], ds["v850"]).astype(np.float32)
    units = {"msl": "hPa", "tcwv": "kg m-2", "u850": "m s-1", "v850": "m s-1", "wind850": "m s-1", "z500": "gpm"}
    for v, u in units.items():
        ds[v].attrs = {"units": u, "cell_method": "mean of 24 hourly analyses, 00-23 UTC"}
    return ds


def download_year(store, year: int, out_path: Path, lat: tuple, lon: tuple, months: list[int]) -> None:
    start = f"{year}-{min(months):02d}-01"
    end_day = pd.Timestamp(year=year, month=max(months), day=1) + pd.offsets.MonthEnd(0)
    end = f"{end_day.date()}T23:00"
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        futures = {n: pool.submit(fetch_variable, store, n, start, end, lat, lon) for n in SOURCES}
        ds = xr.Dataset({n: f.result() for n, f in futures.items()})
    ds = convert_units(ds)
    ds.attrs = {
        "title": f"ERA5 daily (UTC-day) means, Central India box + 1 deg buffer, {year}",
        "source": "ECMWF ERA5 hourly reanalysis (Hersbach et al., 2020) via Earthmover Icechunk "
        "s3://earthmover-icechunk-era5/icechunkV2 (temporal groups)",
        "licence": "Copernicus licence (ERA5, Copernicus Climate Change Service)",
        "time_convention": "value on date D = mean over 00:00-23:00 UTC of D",
    }
    tmp = out_path.with_suffix(".tmp.nc")
    encoding = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
    ds.to_netcdf(tmp, encoding=encoding)
    verify_era5_file(tmp, year=year, months=months, lat=lat, lon=lon)
    tmp.replace(out_path)
    logger.info(f"{year}: saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--years", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    era5 = cfg.era5
    years = args.years or cfg.all_years
    out_dir = cfg.resolve_dataset_root(args.dataset_root) / era5.subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    lat, lon = tuple(era5.lat_range), tuple(era5.lon_range)

    store = None
    for year in years:
        out_path = out_dir / era5.filename_template.format(year=year)
        if out_path.is_file():
            try:
                verify_era5_file(out_path, year=year, months=era5.months, lat=lat, lon=lon)
                logger.info(f"{year}: already present and verified, skipping.")
                continue
            except Exception as exc:  # corrupt/partial file from an earlier run
                logger.warning(f"{year}: existing file failed verification ({exc}); re-downloading.")
        if store is None:
            store = open_session(era5.bucket, era5.prefix, era5.region).store
        for attempt in range(3):
            try:
                download_year(store, year, out_path, lat, lon, era5.months)
                break
            except Exception as exc:
                logger.warning(f"{year}: attempt {attempt + 1} failed: {exc}")
                if attempt == 2:
                    raise
                time.sleep(10)
    logger.info(f"Done. Variables: {ERA5_VARIABLES}")


if __name__ == "__main__":
    main()
