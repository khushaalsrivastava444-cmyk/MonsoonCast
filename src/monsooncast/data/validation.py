"""Data quality validation and integrity audits for scientific meteorological arrays."""

from __future__ import annotations

import calendar
import logging
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when data validation checks fail critical integrity rules."""


def validate_coordinates(ds: xr.Dataset) -> dict[str, Any]:
    """Validate spatial and temporal coordinate dimensions.

    Checks:
    - Presence of time, latitude, and longitude (or lat, lon).
    - Monotonically increasing/decreasing coordinates.
    - Coordinate values within valid geographic bounds for India (6N - 39N, 66E - 101E).
    """
    report: dict[str, Any] = {"passed": True, "errors": [], "warnings": []}

    # Check time coordinate
    if "time" not in ds.coords and "time" not in ds.dims:
        report["passed"] = False
        report["errors"].append("Missing required coordinate: 'time'")
    else:
        # Check monotonicity of time
        times = pd.to_datetime(ds["time"].values)
        if not times.is_monotonic_increasing:
            report["passed"] = False
            report["errors"].append("Time coordinate is not monotonically increasing.")
        if times.has_duplicates:
            report["passed"] = False
            report["errors"].append("Time coordinate contains duplicate timestamps.")

    # Check latitude
    lat_key = "lat" if "lat" in ds.coords else ("latitude" if "latitude" in ds.coords else None)
    if not lat_key:
        report["passed"] = False
        report["errors"].append("Missing latitude coordinate ('lat' or 'latitude').")
    else:
        lats = ds[lat_key].values
        if np.any((lats < 4.0) | (lats > 42.0)):
            report["warnings"].append(
                f"Latitude values range [{lats.min():.2f}, {lats.max():.2f}] extend beyond India domain."
            )

    # Check longitude
    lon_key = "lon" if "lon" in ds.coords else ("longitude" if "longitude" in ds.coords else None)
    if not lon_key:
        report["passed"] = False
        report["errors"].append("Missing longitude coordinate ('lon' or 'longitude').")
    else:
        lons = ds[lon_key].values
        if np.any((lons < 60.0) | (lons > 105.0)):
            report["warnings"].append(
                f"Longitude values range [{lons.min():.2f}, {lons.max():.2f}] extend beyond India domain."
            )

    if not report["passed"]:
        logger.error(f"Coordinate validation failed: {report['errors']}")
        raise DataValidationError(f"Coordinate validation failed: {'; '.join(report['errors'])}")

    return report


def validate_units(
    ds: xr.Dataset, var_name: str = "rain", expected_units: str = "mm/day"
) -> dict[str, Any]:
    """Validate physical units and plausible meteorological bounds."""
    report: dict[str, Any] = {"passed": True, "var_name": var_name, "units": None, "warnings": []}

    if var_name not in ds:
        raise DataValidationError(f"Variable '{var_name}' not found in dataset.")

    attrs = ds[var_name].attrs
    units = attrs.get("units", "unknown")
    report["units"] = units

    # Check for unit scale mismatch (e.g. m/s or m instead of mm/day)
    data = ds[var_name].values
    valid_data = data[(data != -999.0) & (~np.isnan(data))]

    if len(valid_data) > 0:
        max_val = float(np.max(valid_data))
        min_val = float(np.min(valid_data))

        if min_val < -1e-5:
            report["warnings"].append(
                f"Negative rainfall values detected (min={min_val:.4f}). Physical rainfall cannot be negative."
            )

        # If max is less than 0.5 mm in a multi-year monsoon dataset, it may be in meters (m/day)
        if max_val > 0.0 and max_val < 0.5:
            report["warnings"].append(
                f"Suspiciously low max rainfall ({max_val:.4f}). Data may be in meters instead of millimeters."
            )
        elif max_val > 1500.0:
            report["warnings"].append(
                f"Extremely high rainfall value detected ({max_val:.1f} mm/day). Verify gauge calibration."
            )

    return report


def audit_missing_values(
    ds: xr.Dataset, var_name: str = "rain", fill_value: float = -999.0
) -> dict[str, Any]:
    """Compute detailed audit of missing and fill values in the spatial grid."""
    if var_name not in ds:
        raise DataValidationError(f"Variable '{var_name}' not found in dataset.")

    data = ds[var_name].values
    total_cells = int(data.size)
    nan_count = int(np.isnan(data).sum())
    fill_count = int((data == fill_value).sum())
    valid_count = total_cells - nan_count - fill_count

    pct_missing = ((nan_count + fill_count) / total_cells) * 100.0 if total_cells > 0 else 0.0

    return {
        "total_elements": total_cells,
        "nan_count": nan_count,
        "fill_value_count": fill_count,
        "valid_count": valid_count,
        "pct_missing": round(pct_missing, 3),
        "fill_value_used": fill_value,
    }


def check_temporal_monotonicity(times: pd.DatetimeIndex) -> bool:
    """Ensure timestamp index has no backwards jumps and no duplicates."""
    return bool(times.is_monotonic_increasing and not times.has_duplicates)


def audit_imd_coverage(
    ds: xr.Dataset,
    expected_years: list[int] | None = None,
    spatial_bounds: tuple[float, float, float, float] | None = (18.0, 25.0, 73.0, 82.0),
    yearly_records: list[dict[str, Any]] | None = None,
    var_name: str = "rain",
) -> dict[str, Any]:
    """Audit full IMD daily rainfall coverage, continuity, leap years, units, and missingness."""
    if var_name not in ds:
        raise DataValidationError(f"Variable '{var_name}' not found in IMD dataset.")

    times = pd.to_datetime(ds["time"].values)
    years_present = sorted(set(int(y) for y in times.year))

    missing_years: list[int] = []
    if expected_years is not None:
        missing_years = sorted(set(expected_years) - set(years_present))

    # Time continuity against full daily calendar from min date to max date
    full_range = pd.date_range(start=times.min(), end=times.max(), freq="D")
    missing_dates = sorted(set(full_range) - set(times))
    duplicate_count = int(times.duplicated().sum())
    is_monotonic = bool(times.is_monotonic_increasing)

    # Leap-year check per year
    leap_year_issues: list[str] = []
    per_year_summary: dict[int, dict[str, Any]] = {}
    for yr in years_present:
        yr_times = times[times.year == yr]
        expected_days = 366 if calendar.isleap(yr) else 365
        if len(yr_times) != expected_days:
            leap_year_issues.append(f"Year {yr}: found {len(yr_times)} days, expected {expected_days}")
        per_year_summary[yr] = {
            "days": int(len(yr_times)),
            "expected_days": int(expected_days),
            "is_leap": bool(calendar.isleap(yr)),
        }

    # Global rainfall audit
    rain_vals = ds[var_name].values
    nan_count = int(np.isnan(rain_vals).sum())
    valid_mask = ~np.isnan(rain_vals)
    valid_vals = rain_vals[valid_mask]
    negative_count = int((valid_vals < 0.0).sum()) if valid_vals.size > 0 else 0

    # Target spatial bounding box audit (Central India)
    region_audit: dict[str, Any] = {}
    if spatial_bounds is not None:
        lat_min, lat_max, lon_min, lon_max = spatial_bounds
        sub = ds.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
        sub_vals = sub[var_name].values
        sub_nan = int(np.isnan(sub_vals).sum())
        sub_valid = sub_vals[~np.isnan(sub_vals)]
        sub_neg = int((sub_valid < 0.0).sum()) if sub_valid.size > 0 else 0
        region_audit = {
            "bounds": [lat_min, lat_max, lon_min, lon_max],
            "n_lat": int(sub.sizes["lat"]),
            "n_lon": int(sub.sizes["lon"]),
            "total_elements": int(sub_vals.size),
            "missing_nan_count": sub_nan,
            "missing_pct": round((sub_nan / sub_vals.size) * 100.0, 4) if sub_vals.size > 0 else 0.0,
            "negative_invalid_count": sub_neg,
            "min_mm": float(np.min(sub_valid)) if sub_valid.size > 0 else None,
            "max_mm": float(np.max(sub_valid)) if sub_valid.size > 0 else None,
            "p95_mm": float(np.percentile(sub_valid, 95)) if sub_valid.size > 0 else None,
            "extreme_ge50_count": int((sub_valid >= 50.0).sum()) if sub_valid.size > 0 else 0,
        }

    passed = (
        len(missing_years) == 0
        and len(missing_dates) == 0
        and duplicate_count == 0
        and is_monotonic
        and len(leap_year_issues) == 0
        and negative_count == 0
    )

    return {
        "passed": passed,
        "years_present": years_present,
        "n_years": len(years_present),
        "missing_years": missing_years,
        "date_range": [str(times.min().date()), str(times.max().date())],
        "n_days": int(len(times)),
        "missing_dates_count": len(missing_dates),
        "missing_dates_sample": [str(d.date()) for d in missing_dates[:10]],
        "duplicate_timestamps": duplicate_count,
        "is_monotonic_increasing": is_monotonic,
        "leap_year_issues": leap_year_issues,
        "spatial_grid": {
            "n_lat": int(ds.sizes["lat"]),
            "n_lon": int(ds.sizes["lon"]),
            "lat_range": [float(ds["lat"].min()), float(ds["lat"].max())],
            "lon_range": [float(ds["lon"].min()), float(ds["lon"].max())],
            "lat_step": float(np.round(np.median(np.diff(ds["lat"].values)), 4)) if ds.sizes["lat"] > 1 else None,
            "lon_step": float(np.round(np.median(np.diff(ds["lon"].values)), 4)) if ds.sizes["lon"] > 1 else None,
        },
        "units": ds[var_name].attrs.get("units", "unknown"),
        "source_units": ds[var_name].attrs.get("source_units", ds[var_name].attrs.get("units", "unknown")),
        "global_audit": {
            "total_elements": int(rain_vals.size),
            "missing_nan_count": nan_count,
            "missing_pct": round((nan_count / rain_vals.size) * 100.0, 4) if rain_vals.size > 0 else 0.0,
            "negative_invalid_count": negative_count,
            "min_mm": float(np.min(valid_vals)) if valid_vals.size > 0 else None,
            "max_mm": float(np.max(valid_vals)) if valid_vals.size > 0 else None,
        },
        "target_region_audit": region_audit,
        "per_year_days": per_year_summary,
        "yearly_file_audits": yearly_records or [],
        "is_synthetic": bool(ds.attrs.get("is_synthetic", False)),
    }


def audit_era5_coverage(
    ds: xr.Dataset,
    required_vars: tuple[str, ...] = ("z500", "u850", "v850", "msl", "tcwv"),
    expected_years: list[int] | None = None,
    expected_months: list[int] | None = None,
) -> dict[str, Any]:
    """Audit extracted ERA5 reanalysis dataset completeness, missingness, and unit ranges."""
    times = pd.to_datetime(ds["time"].values)
    years_present = sorted(set(int(y) for y in times.year))
    months_present = sorted(set(int(m) for m in times.month))

    missing_vars = [v for v in required_vars if v not in ds]
    missing_years = sorted(set(expected_years) - set(years_present)) if expected_years else []
    missing_months = sorted(set(expected_months) - set(months_present)) if expected_months else []

    var_stats: dict[str, Any] = {}
    warnings: list[str] = []

    expected_bounds = {
        "z500": (4800.0, 6200.0),   # gpm
        "msl": (940.0, 1050.0),     # hPa
        "tcwv": (0.0, 110.0),       # kg m**-2
        "u850": (-60.0, 60.0),      # m s**-1
        "v850": (-60.0, 60.0),      # m s**-1
    }

    any_all_nan = False
    for var in required_vars:
        if var not in ds:
            continue
        arr = ds[var].values
        n_nan = int(np.isnan(arr).sum())
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            any_all_nan = True
            var_stats[var] = {"all_nan": True, "missing_nan_count": n_nan}
            warnings.append(f"ERA5 variable '{var}' contains 100% NaN values.")
            continue

        vmin, vmax = float(np.min(valid)), float(np.max(valid))
        vmean = float(np.mean(valid))
        lo, hi = expected_bounds.get(var, (-1e9, 1e9))
        in_physical_range = (vmin >= lo) and (vmax <= hi)
        if not in_physical_range:
            warnings.append(
                f"ERA5 variable '{var}' range [{vmin:.2f}, {vmax:.2f}] outside expected physical bounds [{lo}, {hi}]."
            )
        var_stats[var] = {
            "units": ds[var].attrs.get("units", "unknown"),
            "source_units": ds[var].attrs.get("source_units", ds[var].attrs.get("units", "unknown")),
            "conversion": ds[var].attrs.get("conversion", "none"),
            "missing_nan_count": n_nan,
            "missing_pct": round((n_nan / arr.size) * 100.0, 4) if arr.size > 0 else 0.0,
            "min": round(vmin, 4),
            "max": round(vmax, 4),
            "mean": round(vmean, 4),
            "in_physical_range": in_physical_range,
        }

    passed = (
        len(missing_vars) == 0
        and len(missing_years) == 0
        and len(missing_months) == 0
        and not any_all_nan
        and check_temporal_monotonicity(times)
    )

    return {
        "passed": passed,
        "years_present": years_present,
        "months_present": months_present,
        "missing_vars": missing_vars,
        "missing_years": missing_years,
        "missing_months": missing_months,
        "n_days": int(len(times)),
        "duplicate_timestamps": int(times.duplicated().sum()),
        "spatial_grid": {
            "n_lat": int(ds.sizes["lat"]),
            "n_lon": int(ds.sizes["lon"]),
            "lat_range": [float(ds["lat"].min()), float(ds["lat"].max())],
            "lon_range": [float(ds["lon"].min()), float(ds["lon"].max())],
        },
        "variables": var_stats,
        "time_alignment_rule": ds.attrs.get("time_alignment_rule", "unknown"),
        "warnings": warnings,
        "is_synthetic": bool(ds.attrs.get("is_synthetic", False)),
    }
