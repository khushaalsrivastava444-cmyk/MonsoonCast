"""Data loaders and adapters for IMD gridded rainfall, ERA5 reanalysis, and NWP forecasts."""

from __future__ import annotations

import calendar
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from monsooncast.config import ERA5Config
from monsooncast.data.validation import (
    DataValidationError,
    audit_era5_coverage,
    check_temporal_monotonicity,
    validate_coordinates,
    validate_units,
)

logger = logging.getLogger(__name__)

STANDARD_GRAVITY = 9.80665  # WMO standard gravity (m s**-2) for geopotential -> gpm


def standardize_dataset_coords(ds: xr.Dataset) -> xr.Dataset:
    """Standardize coordinate and dimension names to ('time', 'lat', 'lon')."""
    rename_map: dict[str, str] = {}
    candidates = list(ds.coords) + [d for d in ds.dims if d not in ds.coords]
    for name in candidates:
        name_lower = str(name).lower()
        if name_lower in ("lat", "latitude", "lats"):
            target = "lat"
        elif name_lower in ("lon", "longitude", "longitudes", "lons"):
            target = "lon"
        elif name_lower in ("time", "times", "date", "dates", "valid_time"):
            target = "time"
        else:
            continue

        if name != target and target not in ds.coords and target not in ds.dims:
            rename_map[name] = target

    if rename_map:
        ds = ds.rename(rename_map)

    # Ensure latitude is sorted ascending
    if "lat" in ds.coords and ds["lat"].size > 1:
        if float(ds["lat"].values[0]) > float(ds["lat"].values[-1]):
            ds = ds.sortby("lat")

    # Ensure longitude is sorted ascending
    if "lon" in ds.coords and ds["lon"].size > 1:
        if float(ds["lon"].values[0]) > float(ds["lon"].values[-1]):
            ds = ds.sortby("lon")

    # Ensure time is datetime64[ns]
    if "time" in ds.coords:
        if not np.issubdtype(ds["time"].dtype, np.datetime64):
            ds = ds.assign_coords(time=pd.to_datetime(ds["time"].values))

    return ds


def load_imd_netcdf(
    filepath: str | Path, var_name: str = "rain", fill_value: float = -999.0
) -> xr.Dataset:
    """Load and validate an official IMD daily gridded rainfall NetCDF file.

    Strictly preserves missing rainfall markers and invalid negative values as NaN
    (never converting missing observations into zero).
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"IMD NetCDF file not found: {path}")

    logger.info(f"Opening IMD NetCDF file: {path.name}")
    try:
        ds = xr.open_dataset(path, engine="netcdf4")
    except Exception:
        ds = xr.open_dataset(path)

    ds = standardize_dataset_coords(ds)

    # Auto-detect rainfall variable if name differs (e.g. 'RAINFALL' in IMD RF25 files)
    if var_name not in ds:
        candidates = [
            v
            for v in ds.data_vars
            if "rain" in v.lower() or "precip" in v.lower() or "rf" in v.lower()
        ]
        if candidates:
            orig_var = candidates[0]
            logger.debug(f"Auto-detected IMD rainfall variable '{orig_var}' -> '{var_name}'")
            ds = ds.rename({orig_var: var_name})
        else:
            raise KeyError(
                f"Variable '{var_name}' not found. Available data variables: {list(ds.data_vars)}"
            )

    # Coordinate and unit validation
    validate_coordinates(ds)
    validate_units(ds, var_name=var_name)

    # Preserve source unit attribution while documenting daily mm/day equivalence
    var_attrs = dict(ds[var_name].attrs)
    source_units = str(var_attrs.get("units", "unknown"))
    var_attrs["source_units"] = source_units
    if source_units.lower() in ("mm", "millimeter", "millimeters"):
        var_attrs["units"] = "mm/day"

    # Load into memory and strictly preserve missing/invalid markers as NaN (NEVER 0.0)
    rain_data = ds[var_name].values.astype(np.float32, copy=True)
    enc_fill = ds[var_name].encoding.get("_FillValue", fill_value)
    fill_mask = np.isclose(rain_data, fill_value, equal_nan=False)
    if enc_fill is not None and not np.isnan(enc_fill):
        fill_mask = fill_mask | np.isclose(rain_data, float(enc_fill), equal_nan=False)

    rain_clean = np.where(fill_mask, np.nan, rain_data)

    # Any remaining negative values indicate corrupt/undocumented missing flags -> NaN, NEVER 0.0
    neg_mask = (~np.isnan(rain_clean)) & (rain_clean < 0.0)
    neg_count = int(np.sum(neg_mask))
    if neg_count > 0:
        logger.warning(
            f"{path.name}: {neg_count} negative rainfall values detected; masking as NaN (not 0.0)."
        )
        rain_clean = np.where(neg_mask, np.nan, rain_clean)

    ds[var_name] = (ds[var_name].dims, rain_clean, var_attrs)
    ds.attrs["provenance"] = f"IMD Daily Gridded Rainfall loaded from {path.name}"
    ds.attrs["source_file"] = str(path)
    ds.attrs["is_synthetic"] = False
    ds.attrs["invalid_negative_masked_count"] = neg_count
    return ds


def load_imd_dataset(
    imd_dir: str | Path,
    years: list[int],
    filename_template: str = "RF25_ind{year}_rfp25.nc",
    var_name: str = "rain",
    fill_value: float = -999.0,
) -> tuple[xr.Dataset, list[dict[str, Any]]]:
    """Load and validate a multi-year IMD daily gridded rainfall archive using load_imd_netcdf().

    Verifies:
    - All expected yearly NetCDF files exist
    - Exact TIME/LATITUDE/LONGITUDE standardization & monotonicity
    - Leap-year day counts (366 vs 365 days)
    - Spatial grid consistency across all yearly files
    - Continuous daily time index with zero duplicates or gaps
    """
    base_dir = Path(imd_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"IMD directory not found: {base_dir}")

    sorted_years = sorted(set(int(y) for y in years))
    expected_paths = [(yr, base_dir / filename_template.format(year=yr)) for yr in sorted_years]
    missing_files = [str(p) for _, p in expected_paths if not p.is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} expected IMD yearly NetCDF file(s) in {base_dir}: "
            f"{missing_files[:5]}{'...' if len(missing_files) > 5 else ''}"
        )

    yearly_datasets: list[xr.Dataset] = []
    yearly_records: list[dict[str, Any]] = []
    ref_lat: np.ndarray | None = None
    ref_lon: np.ndarray | None = None

    for yr, path in expected_paths:
        ds_yr = load_imd_netcdf(path, var_name=var_name, fill_value=fill_value)
        times_yr = pd.to_datetime(ds_yr["time"].values)

        # Leap-year and year coverage check
        expected_days = 366 if calendar.isleap(yr) else 365
        if len(times_yr) != expected_days:
            raise DataValidationError(
                f"IMD file {path.name} has {len(times_yr)} days; expected {expected_days} for year {yr}."
            )
        if not np.all(times_yr.year == yr):
            raise DataValidationError(f"IMD file {path.name} contains timestamps outside year {yr}.")
        if not check_temporal_monotonicity(times_yr):
            raise DataValidationError(f"IMD file {path.name} failed temporal monotonicity/duplicate check.")

        # Spatial grid consistency across years
        lats = ds_yr["lat"].values
        lons = ds_yr["lon"].values
        if ref_lat is None:
            ref_lat, ref_lon = lats, lons
        else:
            if lats.shape != ref_lat.shape or not np.allclose(lats, ref_lat, atol=1e-6):
                raise DataValidationError(f"Latitude grid mismatch in {path.name} vs {sorted_years[0]}.")
            if lons.shape != ref_lon.shape or not np.allclose(lons, ref_lon, atol=1e-6):
                raise DataValidationError(f"Longitude grid mismatch in {path.name} vs {sorted_years[0]}.")

        arr = ds_yr[var_name].values
        valid = arr[~np.isnan(arr)]
        yearly_records.append(
            {
                "year": yr,
                "filename": path.name,
                "n_days": int(len(times_yr)),
                "expected_days": expected_days,
                "is_leap": calendar.isleap(yr),
                "nan_count": int(np.isnan(arr).sum()),
                "invalid_negative_masked": int(ds_yr.attrs.get("invalid_negative_masked_count", 0)),
                "min_mm": float(np.min(valid)) if valid.size > 0 else None,
                "max_mm": float(np.max(valid)) if valid.size > 0 else None,
                "units": str(ds_yr[var_name].attrs.get("units", "unknown")),
            }
        )
        yearly_datasets.append(ds_yr)

    combined = xr.concat(yearly_datasets, dim="time")
    all_times = pd.to_datetime(combined["time"].values)
    if not check_temporal_monotonicity(all_times):
        raise DataValidationError("Combined multi-year IMD dataset contains duplicate or out-of-order timestamps.")

    expected_full_cal = pd.date_range(
        start=f"{sorted_years[0]}-01-01", end=f"{sorted_years[-1]}-12-31", freq="D"
    )
    if len(all_times) != len(expected_full_cal) or not all_times.equals(expected_full_cal):
        missing_dates = sorted(set(expected_full_cal) - set(all_times))
        raise DataValidationError(
            f"IMD multi-year timeline is not continuous ({len(missing_dates)} missing dates, "
            f"e.g. {[str(d.date()) for d in missing_dates[:5]]})."
        )

    combined.attrs["provenance"] = (
        f"IMD 0.25-deg Daily Gridded Rainfall ({sorted_years[0]}-{sorted_years[-1]}, {len(sorted_years)} yearly files)"
    )
    combined.attrs["source_dir"] = str(base_dir)
    combined.attrs["is_synthetic"] = False
    combined.attrs["spatial_resolution_deg"] = (
        float(np.round(np.median(np.diff(ref_lat)), 4)) if ref_lat is not None and len(ref_lat) > 1 else 0.25
    )
    logger.info(
        f"Loaded and validated {len(yearly_datasets)} IMD yearly files "
        f"({sorted_years[0]}-{sorted_years[-1]}, {len(all_times)} continuous days)."
    )
    return combined, yearly_records


def generate_synthetic_monsoon_dataset(
    output_path: str | Path | None = None,
    start_year: int = 2010,
    end_year: int = 2023,
    lat_bounds: tuple[float, float] = (18.0, 25.0),
    lon_bounds: tuple[float, float] = (73.0, 82.0),
    resolution: float = 0.5,
    seed: int = 42,
) -> xr.Dataset:
    """Generate a scientifically structured synthetic monsoon dataset for pipeline validation.

    CRITICAL POLICY:
    - This function is strictly used for software unit tests, integration verification,
      and CI testing when large observational archives are not yet downloaded.
    - It is explicitly marked with `is_synthetic = True` and must never be cited as real evidence.

    Simulates:
    - Summer monsoon seasonality (June-Sept peak in July/August).
    - Orographic rainfall gradient across Western Ghats (high rain on west, rain-shadow on east).
    - Zero-inflated Gamma distribution (many dry/light rain days, realistic extreme tail).
    """
    logger.info("Generating synthetic meteorological test fixture dataset...")
    rng = np.random.default_rng(seed)

    # Coordinate grids
    lats = np.arange(lat_bounds[0], lat_bounds[1] + resolution, resolution)
    lons = np.arange(lon_bounds[0], lon_bounds[1] + resolution, resolution)
    n_lat, n_lon = len(lats), len(lons)

    # Generate daily dates across requested years including pre-monsoon (May) and post-monsoon (October) buffers
    # This guarantees uninterrupted daily continuity for lag calculations on June 1 and target alignment on September 30
    date_list = []
    for year in range(start_year, end_year + 1):
        dates = pd.date_range(start=f"{year}-05-15", end=f"{year}-10-15", freq="D")
        date_list.extend(dates)
    times = pd.DatetimeIndex(date_list)

    # 2D Spatial orographic field (higher towards West: lon 73)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    orographic_factor = np.exp(-(lon_grid - 73.0) / 4.0) + 0.3 * np.sin((lat_grid - 18.0) / 3.0)
    orographic_factor = np.clip(orographic_factor, 0.5, 3.5)

    # Daily temporal seasonality (peak around day 50 of monsoon, ~late July)
    rain_arrays = []
    for t in times:
        doy = t.dayofyear
        # Monsoon seasonal bell curve centered around DOY 205 (July 24)
        seasonal_intensity = np.exp(-((doy - 205) ** 2) / (2 * (30**2)))

        # Spatial rain field
        # Probability of wet day
        p_wet = 0.4 + 0.35 * seasonal_intensity
        wet_mask = rng.random((n_lat, n_lon)) < p_wet

        # Gamma distributed rainfall amounts on wet days
        gamma_shape = 1.2
        gamma_scale = (8.0 + 12.0 * seasonal_intensity) * orographic_factor
        amounts = rng.gamma(shape=gamma_shape, scale=gamma_scale, size=(n_lat, n_lon))

        # Occasional synoptic monsoon depression causing extreme event (> 50 mm/day)
        if rng.random() < 0.08 * seasonal_intensity:
            depression_center_lat = rng.choice(lats)
            depression_center_lon = rng.choice(lons)
            dist_sq = (lat_grid - depression_center_lat) ** 2 + (
                lon_grid - depression_center_lon
            ) ** 2
            depression_rain = 75.0 * np.exp(-dist_sq / 4.0)
            amounts += depression_rain

        rain_day = np.where(wet_mask, amounts, 0.0)
        rain_day = np.round(rain_day, 2)
        rain_arrays.append(rain_day)

    rain_tensor = np.stack(rain_arrays, axis=0)  # (time, lat, lon)

    ds = xr.Dataset(
        data_vars={
            "rain": (
                ["time", "lat", "lon"],
                rain_tensor,
                {"units": "mm/day", "long_name": "Daily Rainfall"},
            )
        },
        coords={"time": times, "lat": lats, "lon": lons},
        attrs={
            "title": "MonsoonCast Synthetic Testing NetCDF Dataset",
            "is_synthetic": 1,
            "synthetic_disclaimer": "FOR PIPELINE INTEGRATION TESTS ONLY. DO NOT USE AS REAL CLIMATE DATA.",
            "spatial_resolution_deg": float(resolution),
            "source": "MonsoonCast Synthetic Meteorological Generator",
        },
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(out)
        logger.info(f"Saved synthetic dataset to: {out} ({ds['rain'].shape})")

    return ds


def generate_synthetic_era5_dataset(
    output_path: str | Path | None = None,
    rainfall_ds: xr.Dataset | None = None,
    start_year: int = 2010,
    end_year: int = 2023,
    lat_bounds: tuple[float, float] = (18.0, 25.0),
    lon_bounds: tuple[float, float] = (73.0, 82.0),
    resolution: float = 0.5,
    seed: int = 42,
) -> xr.Dataset:
    """Generate physically plausible synthetic atmospheric reanalysis fields.

    Coupled dynamics:
    - High TCWV (55-70 kg/m2) preceding heavy precipitation.
    - Low-pressure anomalies (monsoon depression trough) down to 995 hPa.
    - Strong southwesterly low-level jet (u850 ~ 12-25 m/s, v850 ~ 5-15 m/s).
    - Lowered geopotential height at 500 hPa (z500 ~ 5820-5880 gpm).
    """
    logger.info("Generating synthetic atmospheric reanalysis (ERA5) test fixture...")
    rng = np.random.default_rng(seed)

    if rainfall_ds is not None:
        times = pd.DatetimeIndex(rainfall_ds["time"].values)
        lats = rainfall_ds["lat"].values
        lons = rainfall_ds["lon"].values
        rain_vals = rainfall_ds["rain"].values  # (time, lat, lon)
    else:
        date_list = []
        for year in range(start_year, end_year + 1):
            dates = pd.date_range(start=f"{year}-05-15", end=f"{year}-10-15", freq="D")
            date_list.extend(dates)
        times = pd.DatetimeIndex(date_list)
        lats = np.arange(lat_bounds[0], lat_bounds[1] + resolution, resolution)
        lons = np.arange(lon_bounds[0], lon_bounds[1] + resolution, resolution)
        rain_vals = np.zeros((len(times), len(lats), len(lons)))

    n_time, n_lat, n_lon = len(times), len(lats), len(lons)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Base monsoon climate state
    # MSLP: ~1004 hPa background, decreasing towards north (monsoon trough at ~24N)
    base_msl = 1008.0 - (lat_grid - 18.0) * 0.8  # (lat, lon)
    # TCWV: ~45 kg/m2 background, higher towards south and coasts
    base_tcwv = 48.0 + (25.0 - lat_grid) * 0.5 - (lon_grid - 73.0) * 0.4
    # U850: Westerly monsoon jet (~12 m/s)
    base_u850 = 12.0 + (lat_grid - 18.0) * 0.3
    # V850: Southerly component (~6 m/s)
    base_v850 = 6.0 - (lat_grid - 18.0) * 0.2
    # Z500: ~5860 gpm
    base_z500 = 5860.0 + (lat_grid - 18.0) * 2.0

    msl_arrays = []
    tcwv_arrays = []
    u850_arrays = []
    v850_arrays = []
    z500_arrays = []

    for t in range(n_time):
        day_rain = rain_vals[t] if rain_vals is not None else np.zeros((n_lat, n_lon))
        # Atmospheric depression anomaly linked with rainfall intensity
        rain_norm = np.clip(day_rain / 50.0, 0.0, 2.5)

        # MSLP anomaly: drop by up to 10 hPa in heavy rain regions
        msl_t = base_msl - 6.0 * rain_norm + rng.normal(0, 0.8, size=(n_lat, n_lon))
        # TCWV: surge by up to 18 kg/m2 during moist convection
        tcwv_t = base_tcwv + 12.0 * rain_norm + rng.normal(0, 1.5, size=(n_lat, n_lon))
        tcwv_t = np.clip(tcwv_t, 30.0, 75.0)
        # Low-level jet acceleration: U850 increases by up to 8 m/s
        u850_t = base_u850 + 5.0 * rain_norm + rng.normal(0, 1.2, size=(n_lat, n_lon))
        v850_t = base_v850 + 3.0 * rain_norm + rng.normal(0, 1.0, size=(n_lat, n_lon))
        # Mid-level geopotential height dip
        z500_t = base_z500 - 20.0 * rain_norm + rng.normal(0, 3.0, size=(n_lat, n_lon))

        msl_arrays.append(msl_t.astype(np.float32))
        tcwv_arrays.append(tcwv_t.astype(np.float32))
        u850_arrays.append(u850_t.astype(np.float32))
        v850_arrays.append(v850_t.astype(np.float32))
        z500_arrays.append(z500_t.astype(np.float32))

    ds_era5 = xr.Dataset(
        data_vars={
            "msl": (["time", "lat", "lon"], np.stack(msl_arrays, axis=0), {"units": "hPa", "long_name": "Mean Sea Level Pressure"}),
            "tcwv": (["time", "lat", "lon"], np.stack(tcwv_arrays, axis=0), {"units": "kg m**-2", "long_name": "Total Column Water Vapour"}),
            "u850": (["time", "lat", "lon"], np.stack(u850_arrays, axis=0), {"units": "m s**-1", "long_name": "Zonal Wind at 850 hPa"}),
            "v850": (["time", "lat", "lon"], np.stack(v850_arrays, axis=0), {"units": "m s**-1", "long_name": "Meridional Wind at 850 hPa"}),
            "z500": (["time", "lat", "lon"], np.stack(z500_arrays, axis=0), {"units": "gpm", "long_name": "Geopotential Height at 500 hPa"}),
        },
        coords={"time": times, "lat": lats, "lon": lons},
        attrs={
            "title": "MonsoonCast Synthetic Coupled ERA5 Atmospheric Reanalysis",
            "is_synthetic": 1,
            "synthetic_disclaimer": "SYNTHETIC FIXTURE FOR PIPELINE TESTING ONLY. DO NOT USE AS REAL REANALYSIS.",
            "source": "MonsoonCast Reanalysis Generator",
        },
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ds_era5.to_netcdf(out)
        logger.info(f"Saved synthetic ERA5 dataset to: {out}")

    return ds_era5


class ERA5Adapter:
    """Adapter for ERA5 atmospheric reanalysis via local NetCDF files or Earthmover Icechunk."""

    def __init__(
        self,
        data_dir: str | Path = "data/raw/era5",
        icechunk_config: ERA5Config | dict[str, Any] | None = None,
        allow_synthetic_fallback: bool = True,
    ):
        self.data_dir = Path(data_dir)
        if isinstance(icechunk_config, ERA5Config):
            self.era5_cfg = icechunk_config
        elif isinstance(icechunk_config, dict):
            self.era5_cfg = ERA5Config.model_validate(icechunk_config)
        else:
            self.era5_cfg = ERA5Config()
        self.allow_synthetic_fallback = allow_synthetic_fallback

    def is_available(self) -> bool:
        """Check if real or cached ERA5 NetCDF files exist locally."""
        if not self.data_dir.is_dir():
            return False
        files = list(self.data_dir.glob("*.nc"))
        if not self.allow_synthetic_fallback:
            files = [f for f in files if "synthetic" not in f.name.lower()]
        return len(files) > 0

    def connect_icechunk(self):
        """Open a read-only session to Earthmover's public Icechunk ERA5 repository."""
        try:
            import icechunk
            import zarr  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Icechunk ERA5 access requires 'icechunk' and 'zarr'. "
                "Install them with: pip install icechunk zarr"
            ) from exc

        logger.info(
            f"Connecting to Icechunk ERA5 s3://{self.era5_cfg.bucket}/{self.era5_cfg.prefix} "
            f"(region={self.era5_cfg.region}, branch={self.era5_cfg.branch}, anonymous={self.era5_cfg.anonymous})..."
        )
        storage = icechunk.s3_storage(
            bucket=self.era5_cfg.bucket,
            prefix=self.era5_cfg.prefix,
            region=self.era5_cfg.region,
            anonymous=self.era5_cfg.anonymous,
        )
        repo = icechunk.Repository.open(storage)
        return repo.readonly_session(self.era5_cfg.branch)

    @staticmethod
    def _subset_icechunk_coords(
        ds: xr.Dataset,
        lat_bounds: tuple[float, float],
        lon_bounds: tuple[float, float],
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
    ) -> xr.Dataset:
        """Lazily subset global Icechunk ERA5 dataset to region and time slice before download."""
        lat_min, lat_max = lat_bounds
        lon_min, lon_max = lon_bounds

        lats = ds["latitude"].values
        lat_slice = slice(lat_max, lat_min) if lats[0] > lats[-1] else slice(lat_min, lat_max)
        lons = ds["longitude"].values
        lon_slice = slice(lon_max, lon_min) if lons[0] > lons[-1] else slice(lon_min, lon_max)

        # Clip requested timestamps safely against repository bounds
        repo_min = pd.Timestamp(ds["valid_time"].values[0])
        repo_max = pd.Timestamp(ds["valid_time"].values[-1])
        t0 = max(start_time, repo_min)
        t1 = min(end_time, repo_max)
        if t0 > t1:
            raise DataValidationError(
                f"Requested ERA5 period [{start_time}, {end_time}] outside repository bounds [{repo_min}, {repo_max}]."
            )

        sub = ds.sel(valid_time=slice(t0, t1), latitude=lat_slice, longitude=lon_slice)
        # Drop auxiliary static surface fields so only (time, lat, lon) coords remain
        drop_coords = [c for c in sub.coords if c not in ("valid_time", "pressure_level", "latitude", "longitude")]
        if drop_coords:
            sub = sub.drop_vars(drop_coords, errors="ignore")
        return sub

    @staticmethod
    def _convert_and_map_era5_variables(
        ds_press_sub: xr.Dataset,
        ds_single_sub: xr.Dataset,
        pressure_levels: dict[str, int] | None = None,
    ) -> xr.Dataset:
        """Select required pressure levels, map variable names, and convert physical units."""
        levels = pressure_levels or {"z": 500, "u": 850, "v": 850}
        required_press = {"z": levels.get("z", 500), "u": levels.get("u", 850), "v": levels.get("v", 850)}
        avail_levels = [float(x) for x in ds_press_sub["pressure_level"].values]

        data_vars: dict[str, xr.DataArray] = {}

        for pvar, lvl in required_press.items():
            if pvar not in ds_press_sub:
                raise KeyError(f"Required ERA5 pressure variable '{pvar}' not found in dataset.")
            if float(lvl) not in avail_levels:
                raise KeyError(
                    f"Required pressure level {lvl} hPa for '{pvar}' not found. Available levels: {avail_levels}"
                )
            da = ds_press_sub[pvar].sel(pressure_level=float(lvl)).drop_vars("pressure_level", errors="ignore")
            attrs = dict(da.attrs)
            raw_unit = str(attrs.get("units", attrs.get("GRIB_units", "unknown")))
            attrs["source_units"] = raw_unit

            if pvar == "z":
                # Convert geopotential (m^2 s^-2) -> geopotential height (gpm)
                arr = da.values.astype(np.float32)
                if raw_unit in ("m**2 s**-2", "m2 s-2", "m^2/s^2", "m**2/s**2") or float(np.nanmedian(arr)) > 20000.0:
                    arr = arr / np.float32(STANDARD_GRAVITY)
                    attrs["units"] = "gpm"
                    attrs["long_name"] = "Geopotential Height at 500 hPa"
                    attrs["conversion"] = f"Divided geopotential by WMO gravity ({STANDARD_GRAVITY} m s^-2)"
                da_out = xr.DataArray(arr, coords=da.coords, dims=da.dims, attrs=attrs)
                data_vars[f"z{lvl}"] = da_out
            else:
                attrs["units"] = raw_unit if raw_unit != "unknown" else "m s**-1"
                attrs["conversion"] = "none"
                da_out = xr.DataArray(da.values.astype(np.float32), coords=da.coords, dims=da.dims, attrs=attrs)
                data_vars[f"{pvar}{lvl}"] = da_out

        for svar in ("msl", "tcwv"):
            if svar not in ds_single_sub:
                raise KeyError(f"Required ERA5 single-level variable '{svar}' not found in dataset.")
            da = ds_single_sub[svar]
            attrs = dict(da.attrs)
            raw_unit = str(attrs.get("units", attrs.get("GRIB_units", "unknown")))
            attrs["source_units"] = raw_unit
            arr = da.values.astype(np.float32)

            if svar == "msl":
                # Convert Pascals (Pa) -> hectopascals (hPa)
                if raw_unit.lower() == "pa" or float(np.nanmedian(arr)) > 2000.0:
                    arr = arr / np.float32(100.0)
                    attrs["units"] = "hPa"
                    attrs["conversion"] = "Divided Pa by 100.0 to obtain hPa"
                else:
                    attrs["conversion"] = "none"
            else:
                attrs["units"] = raw_unit if raw_unit != "unknown" else "kg m**-2"
                attrs["conversion"] = "none"

            data_vars[svar] = xr.DataArray(arr, coords=da.coords, dims=da.dims, attrs=attrs)

        return xr.Dataset(data_vars)

    @staticmethod
    def aggregate_to_daily(
        ds_hourly: xr.Dataset,
        time_alignment: str = "imd_window_03utc",
        cutoff_utc_hour: int = 3,
    ) -> xr.Dataset:
        """Aggregate hourly ERA5 fields into daily timestamps aligned to IMD cutoff.

        Rules:
        - 'imd_window_03utc': Aggregates hours in (D - 1d 03:00 UTC, D 03:00 UTC] onto
          date D (matching IMD's 08:30 IST = 03:00 UTC 24h observation window & prediction cutoff).
        - 'utc_daily_mean': Standard 00:00-23:00 UTC daily mean for calendar date D.
        """
        ds_std = standardize_dataset_coords(ds_hourly)
        times = pd.to_datetime(ds_std["time"].values)

        if time_alignment == "imd_window_03utc":
            # Shift backward by cutoff_utc_hour + 1e-9?
            # Wait: window (D-1 03:00, D 03:00] maps hour 04..23 of D-1 and 00..03 of D to D.
            # Shifting forward by (23 - cutoff_utc_hour) hours assigns D-1 04:00..D 03:00 -> D 00:00..23:00
            shift_hours = 23 - int(cutoff_utc_hour)
            assigned_dates = (times + pd.Timedelta(hours=shift_hours)).floor("D")
            rule_desc = (
                f"24h_mean_ending_{cutoff_utc_hour:02d}00UTC_matching_IMD_0830IST_cutoff "
                f"(hours (t-1d {cutoff_utc_hour:02d}:00 UTC, t {cutoff_utc_hour:02d}:00 UTC] -> date t)"
            )
        elif time_alignment == "utc_daily_mean":
            assigned_dates = times.floor("D")
            rule_desc = "utc_daily_mean_0000_to_2300UTC"
        else:
            raise ValueError(f"Unsupported ERA5 time_alignment mode: '{time_alignment}'")

        ds_tagged = ds_std.assign_coords(time=assigned_dates)
        # Preserve variable attributes cleanly across groupby mean
        var_attrs = {v: dict(ds_tagged[v].attrs) for v in ds_tagged.data_vars}
        ds_daily = ds_tagged.groupby("time").mean(dim="time", skipna=True)
        for v, attrs in var_attrs.items():
            ds_daily[v].attrs = attrs
            ds_daily[v] = ds_daily[v].astype(np.float32)

        ds_daily = standardize_dataset_coords(ds_daily)
        ds_daily.attrs["time_alignment_rule"] = rule_desc
        ds_daily.attrs["cutoff_utc_hour"] = int(cutoff_utc_hour)
        return ds_daily

    def fetch_icechunk_period(
        self,
        years: list[int],
        months: list[int] = [5, 6, 7, 8, 9, 10],
        lat_bounds: tuple[float, float] = (18.0, 25.0),
        lon_bounds: tuple[float, float] = (73.0, 82.0),
        refresh_cache: bool = False,
        session: Any | None = None,
    ) -> xr.Dataset:
        """Fetch and cache regional Central India daily ERA5 predictors from Icechunk year-by-year."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        sorted_years = sorted(set(int(y) for y in years))
        sorted_months = sorted(set(int(m) for m in months))
        month_tag = f"m{sorted_months[0]:02d}_{sorted_months[-1]:02d}"
        align_mode = self.era5_cfg.time_alignment

        ds_press_remote = None
        ds_single_remote = None
        yearly_daily: list[xr.Dataset] = []

        for yr in sorted_years:
            cache_file = self.data_dir / f"era5_ci_{yr}_{month_tag}_{align_mode}.nc"
            if cache_file.is_file() and not refresh_cache:
                logger.info(f"Loading cached regional ERA5 NetCDF: {cache_file.name}")
                ds_yr = standardize_dataset_coords(xr.open_dataset(cache_file))
                yearly_daily.append(ds_yr)
                continue

            if ds_press_remote is None or ds_single_remote is None:
                active_session = session or self.connect_icechunk()
                ds_press_remote = xr.open_zarr(
                    active_session.store, group=self.era5_cfg.pressure_group, consolidated=False
                )
                ds_single_remote = xr.open_zarr(
                    active_session.store, group=self.era5_cfg.single_group, consolidated=False
                )

            m_start, m_end = min(sorted_months), max(sorted_months)
            last_dom = calendar.monthrange(yr, m_end)[1]
            # Include 1-day lookback buffer so first day of m_start has full 24h ending 03:00 UTC
            start_dt = pd.Timestamp(year=yr, month=m_start, day=1) - pd.Timedelta(days=1)
            end_dt = pd.Timestamp(year=yr, month=m_end, day=last_dom, hour=23)

            logger.info(
                f"Extracting ERA5 Icechunk for {yr} (months={sorted_months}, "
                f"lat={lat_bounds}, lon={lon_bounds})..."
            )
            p_sub = self._subset_icechunk_coords(
                ds_press_remote[["z", "u", "v"]], lat_bounds, lon_bounds, start_dt, end_dt
            ).compute()
            s_sub = self._subset_icechunk_coords(
                ds_single_remote[["msl", "tcwv"]], lat_bounds, lon_bounds, start_dt, end_dt
            ).compute()

            ds_hourly = self._convert_and_map_era5_variables(
                p_sub, s_sub, pressure_levels=self.era5_cfg.pressure_levels
            )
            ds_daily = self.aggregate_to_daily(
                ds_hourly,
                time_alignment=align_mode,
                cutoff_utc_hour=self.era5_cfg.cutoff_utc_hour,
            )

            # Filter strictly to requested year & months after window aggregation
            t_idx = pd.to_datetime(ds_daily["time"].values)
            keep_mask = (t_idx.year == yr) & (t_idx.month.isin(sorted_months))
            ds_daily = ds_daily.isel(time=keep_mask)

            # Validate extracted slice before caching
            audit = audit_era5_coverage(
                ds_daily,
                required_vars=("z500", "u850", "v850", "msl", "tcwv"),
                expected_years=[yr],
                expected_months=sorted_months,
            )
            if not audit["passed"]:
                raise DataValidationError(f"ERA5 validation failed for {yr}: {audit}")

            ds_daily.attrs.update(
                {
                    "title": f"ERA5 Central India Daily Predictors ({yr})",
                    "source": f"ECMWF ERA5 via Earthmover Icechunk (s3://{self.era5_cfg.bucket}/{self.era5_cfg.prefix})",
                    "is_synthetic": 0,
                    "diagnostic_role": "retrospective_reanalysis_not_operational_forecast",
                }
            )
            tmp_cache = cache_file.with_suffix(".tmp.nc")
            ds_daily.to_netcdf(tmp_cache)
            tmp_cache.replace(cache_file)
            logger.info(f"Cached regional ERA5 NetCDF: {cache_file.name} ({ds_daily.sizes['time']} days)")
            yearly_daily.append(ds_daily)

        combined = xr.concat(yearly_daily, dim="time") if len(yearly_daily) > 1 else yearly_daily[0]
        combined = standardize_dataset_coords(combined)
        combined.attrs["is_synthetic"] = False
        combined.attrs["provenance"] = (
            f"ECMWF ERA5 Icechunk ({sorted_years[0]}-{sorted_years[-1]}, months={sorted_months})"
        )
        return combined

    @staticmethod
    def align_to_rainfall_grid(
        era5_ds: xr.Dataset,
        rainfall_ds: xr.Dataset,
        require_full_coverage: bool = True,
    ) -> xr.Dataset:
        """Align ERA5 spatial and temporal coordinates strictly to reference IMD rainfall grid."""
        era5_std = standardize_dataset_coords(era5_ds)
        rain_std = standardize_dataset_coords(rainfall_ds)

        rain_times = pd.to_datetime(rain_std["time"].values)
        era5_times = pd.to_datetime(era5_std["time"].values)

        overlap = rain_times.isin(era5_times)
        if require_full_coverage and not np.all(overlap):
            missing_t = rain_times[~overlap]
            raise DataValidationError(
                f"ERA5 temporal coverage incomplete relative to IMD grid: "
                f"{len(missing_t)} missing date(s), e.g. {[str(d.date()) for d in missing_t[:5]]}."
            )

        # Align spatial grid (exact match or reindex nearest within 0.01 deg tolerance)
        rain_lats = rain_std["lat"].values
        rain_lons = rain_std["lon"].values
        lat_match = era5_std.sizes["lat"] == len(rain_lats) and np.allclose(
            era5_std["lat"].values, rain_lats, atol=1e-4
        )
        lon_match = era5_std.sizes["lon"] == len(rain_lons) and np.allclose(
            era5_std["lon"].values, rain_lons, atol=1e-4
        )
        if not (lat_match and lon_match):
            era5_std = era5_std.sel(lat=rain_lats, lon=rain_lons, method="nearest", tolerance=0.26)
            era5_std = era5_std.assign_coords(lat=rain_lats, lon=rain_lons)

        aligned = era5_std.reindex(time=rain_times)
        return aligned

    def load_variables(
        self,
        variables: list[str] | None = None,
        generate_fixture_if_missing: bool | None = None,
        rainfall_ds: xr.Dataset | None = None,
        years: list[int] | None = None,
        months: list[int] | None = None,
        lat_bounds: tuple[float, float] = (18.0, 25.0),
        lon_bounds: tuple[float, float] = (73.0, 82.0),
        refresh_cache: bool = False,
    ) -> xr.Dataset:
        """Load ERA5 atmospheric variables via Icechunk, local NetCDF, or synthetic fixture."""
        allow_synth = (
            self.allow_synthetic_fallback
            if generate_fixture_if_missing is None
            else (self.allow_synthetic_fallback and generate_fixture_if_missing)
        )

        # Guard: Never combine synthetic ERA5 with real IMD observations
        rain_is_real = (
            rainfall_ds is not None and rainfall_ds.attrs.get("is_synthetic") in (False, 0, "false")
        )
        if rain_is_real and self.era5_cfg.source == "synthetic":
            raise DataValidationError(
                "Refusing to combine real IMD rainfall observations with synthetic ERA5 data."
            )

        if self.era5_cfg.source == "icechunk":
            if years is None and rainfall_ds is not None:
                years = sorted(set(int(y) for y in pd.to_datetime(rainfall_ds["time"].values).year))
            years = years or [2020]
            months = months or self.era5_cfg.months
            ds = self.fetch_icechunk_period(
                years=years,
                months=months,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                refresh_cache=refresh_cache,
            )
            if rainfall_ds is not None:
                ds = self.align_to_rainfall_grid(ds, rainfall_ds, require_full_coverage=True)
            return ds

        if self.is_available():
            files = sorted(self.data_dir.glob("*.nc"))
            if not allow_synth:
                files = [f for f in files if "synthetic" not in f.name.lower()]
            logger.info(f"Loading {len(files)} local ERA5 NetCDF files from {self.data_dir}...")
            ds = xr.open_mfdataset(files)
            ds = standardize_dataset_coords(ds)
            if not allow_synth and bool(ds.attrs.get("is_synthetic", False)):
                raise DataValidationError(
                    "Found synthetic ERA5 fixture while observational mode requires real reanalysis data."
                )
            if rainfall_ds is not None:
                ds = self.align_to_rainfall_grid(ds, rainfall_ds, require_full_coverage=rain_is_real)
            return ds

        if allow_synth and not rain_is_real:
            logger.warning(
                f"ERA5 data not found in {self.data_dir}. Generating synthetic coupled atmospheric reanalysis fixture..."
            )
            fixture_path = self.data_dir / "era5_synthetic_coupled.nc"
            return generate_synthetic_era5_dataset(output_path=fixture_path, rainfall_ds=rainfall_ds)

        raise FileNotFoundError(
            f"Real ERA5 reanalysis data unavailable (data_dir={self.data_dir}, source={self.era5_cfg.source}). "
            "Synthetic fallback is disabled in observational mode."
        )


class ForecastEnsembleAdapter:
    """Adapter for Numerical Weather Prediction (NWP) Ensemble Member Forecasts (e.g., TIGGE/ECMWF).

    Enforces strict issue-time, lead-time, and valid-time causality:
    valid_time = initialization_time + lead_time
    """

    def __init__(self, data_dir: str | Path = "data/raw/tigge"):
        self.data_dir = Path(data_dir)

    def is_available(self) -> bool:
        return self.data_dir.is_dir() and any(self.data_dir.glob("*.nc"))

    def generate_synthetic_forecasts(
        self,
        obs_ds: xr.Dataset,
        lead_time_hours: int = 24,
        n_members: int = 10,
        output_path: str | Path | None = None,
        seed: int = 42,
    ) -> xr.Dataset:
        """Generate synthetic NWP ensemble forecasts with issue-time and lead-time alignment.

        Simulates ensemble member forecasts around observed precipitation with
        realistic chaotic dispersion:
        f_m(t_valid) = R(t_valid) + bias + noise_m
        """
        logger.info(f"Generating synthetic NWP {n_members}-member forecast ensemble (lead={lead_time_hours}h)...")
        rng = np.random.default_rng(seed)

        valid_times = pd.DatetimeIndex(obs_ds["time"].values)
        init_times = valid_times - pd.Timedelta(hours=lead_time_hours)
        lats = obs_ds["lat"].values
        lons = obs_ds["lon"].values
        rain_obs = obs_ds["rain"].values  # (time, lat, lon)

        members = [f"mem_{m:02d}" for m in range(1, n_members + 1)]
        forecast_members = []

        for m in range(n_members):
            # Member perturbation (lead-time dependent uncertainty)
            spread_factor = 0.25 * (lead_time_hours / 24.0)
            member_noise = rng.normal(0.0, 4.0 + spread_factor * rain_obs, size=rain_obs.shape)
            member_fc = np.clip(rain_obs + member_noise, 0.0, None)
            forecast_members.append(member_fc.astype(np.float32))

        fc_tensor = np.stack(forecast_members, axis=1)  # (time, member, lat, lon)

        ds_fc = xr.Dataset(
            data_vars={
                "tp": (["time", "member", "lat", "lon"], fc_tensor, {"units": "mm", "long_name": "Total Precipitation Forecast"}),
                "ens_mean": (["time", "lat", "lon"], np.mean(fc_tensor, axis=1), {"units": "mm"}),
                "ens_spread": (["time", "lat", "lon"], np.std(fc_tensor, axis=1), {"units": "mm"}),
            },
            coords={
                "time": valid_times,
                "initialization_time": ("time", init_times),
                "member": members,
                "lat": lats,
                "lon": lons,
            },
            attrs={
                "title": f"MonsoonCast Synthetic NWP Forecast Ensemble ({lead_time_hours}h lead)",
                "lead_time_hours": lead_time_hours,
                "n_members": n_members,
                "is_synthetic": 1,
            },
        )

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            ds_fc.to_netcdf(out)
            logger.info(f"Saved synthetic forecast ensemble to: {out}")

        return ds_fc
