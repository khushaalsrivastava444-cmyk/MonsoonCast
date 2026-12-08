"""Integration and unit tests for real IMD 0.25-deg + ERA5 Icechunk data integration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from monsooncast.config import ERA5Config, load_config, load_data_config, resolve_dataset_root
from monsooncast.data.loaders import (
    STANDARD_GRAVITY,
    ERA5Adapter,
    load_imd_dataset,
    load_imd_netcdf,
    standardize_dataset_coords,
)
from monsooncast.data.preprocessing import subset_spatial
from monsooncast.data.validation import DataValidationError, audit_era5_coverage, audit_imd_coverage
from monsooncast.features.engineering import build_tabular_feature_dataset

# MONSOONCAST_DATASET_ROOT env var, else ./DataSet Monssoncast; real-data tests skip if absent.
EXTERNAL_DATASET_ROOT = resolve_dataset_root()
IMD_DIR = EXTERNAL_DATASET_ROOT / "IMD"


def test_standardize_coords_handles_exact_uppercase_time_lat_lon():
    """Verify standardize_dataset_coords recognizes exact uppercase TIME, LATITUDE, LONGITUDE."""
    times = pd.date_range("2020-05-01", periods=4, freq="D")
    lats = np.array([25.0, 24.75, 24.5])  # descending
    lons = np.array([75.0, 74.75])  # descending
    data = np.ones((4, 3, 2), dtype=np.float32)

    ds = xr.Dataset(
        data_vars={"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], data)},
        coords={"TIME": times, "LATITUDE": lats, "LONGITUDE": lons},
    )

    std = standardize_dataset_coords(ds)
    assert "time" in std.coords and "time" in std.dims
    assert "lat" in std.coords and "lat" in std.dims
    assert "lon" in std.coords and "lon" in std.dims
    assert "TIME" not in std.coords and "TIME" not in std.dims
    assert np.all(np.diff(std["lat"].values) > 0)
    assert np.all(np.diff(std["lon"].values) > 0)
    assert np.issubdtype(std["time"].dtype, np.datetime64)


def test_missing_rainfall_never_turned_into_zero(tmp_path):
    """Verify -999.0 fill values, NaNs, and invalid negative rainfall NEVER become 0.0."""
    times = pd.date_range("2020-05-01", periods=10, freq="D")
    lats = np.array([20.0, 20.5])
    lons = np.array([76.0, 76.5])

    rain = np.full((10, 2, 2), 12.0, dtype=np.float32)
    rain[2, 0, 0] = -999.0  # standard IMD missing marker
    rain[4, 0, 0] = np.nan  # NaN missing observation
    rain[6, 1, 1] = -5.0    # invalid negative observation

    nc_path = tmp_path / "RF25_ind2020_rfp25.nc"
    ds_raw = xr.Dataset(
        data_vars={"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], rain, {"units": "mm"})},
        coords={"TIME": times, "LATITUDE": lats, "LONGITUDE": lons},
    )
    ds_raw.to_netcdf(nc_path)

    loaded = load_imd_netcdf(nc_path, var_name="rain", fill_value=-999.0)
    arr = loaded["rain"].values
    assert np.isnan(arr[2, 0, 0]), "-999.0 must become NaN, never 0.0"
    assert np.isnan(arr[4, 0, 0]), "NaN must stay NaN, never 0.0"
    assert np.isnan(arr[6, 1, 1]), "Invalid negative rainfall must become NaN, never 0.0"
    assert arr[0, 0, 0] == pytest.approx(12.0)

    # Also verify build_tabular_feature_dataset drops missing rainfall rows rather than filling 0.0
    df_tab = build_tabular_feature_dataset(
        loaded,
        monsoon_months=[5],
        target_within_season_only=True,
        missing_predictor_policy="drop",
    )
    # Valid rows must have zero NaNs and must NEVER have fabricated 0.0 rainfall values
    assert not df_tab[["rain_current", "rain_lag1"]].isna().any().any()
    assert (df_tab["rain_current"] > 0.0).all()


def test_era5_unit_conversion_and_imd_window_alignment():
    """Verify ERA5 z500 (m^2/s^2 -> gpm), msl (Pa -> hPa), and 08:30 IST (03:00 UTC) aggregation."""
    # Construct 48 hourly steps from 2020-05-01 00:00 UTC to 2020-05-02 23:00 UTC
    hours = pd.date_range("2020-05-01 00:00", "2020-05-02 23:00", freq="h")
    lats = np.array([25.0, 24.75])  # descending like Icechunk ERA5
    lons = np.array([75.0, 75.25])
    levels = np.array([850.0, 500.0])

    # Mark hours belonging to IMD window for 2020-05-02:
    # Window (2020-05-01 03:00 UTC, 2020-05-02 03:00 UTC] = 2020-05-01 04:00..23:00 + 2020-05-02 00:00..03:00
    in_may2_window = (hours > pd.Timestamp("2020-05-01 03:00")) & (hours <= pd.Timestamp("2020-05-02 03:00"))

    z_data = np.full((len(hours), 2, 2, 2), 5800.0 * STANDARD_GRAVITY, dtype=np.float32)
    z_data[in_may2_window, 1, :, :] = 5850.0 * STANDARD_GRAVITY  # pressure level 500 = idx 1

    u_data = np.full((len(hours), 2, 2, 2), 10.0, dtype=np.float32)
    u_data[in_may2_window, 0, :, :] = 15.0  # pressure level 850 = idx 0
    v_data = np.full((len(hours), 2, 2, 2), 5.0, dtype=np.float32)

    msl_data = np.full((len(hours), 2, 2), 100500.0, dtype=np.float32)  # Pa
    msl_data[in_may2_window] = 100200.0
    tcwv_data = np.full((len(hours), 2, 2), 45.0, dtype=np.float32)
    tcwv_data[in_may2_window] = 60.0

    ds_press = xr.Dataset(
        data_vars={
            "z": (["valid_time", "pressure_level", "latitude", "longitude"], z_data, {"units": "m**2 s**-2"}),
            "u": (["valid_time", "pressure_level", "latitude", "longitude"], u_data, {"units": "m s**-1"}),
            "v": (["valid_time", "pressure_level", "latitude", "longitude"], v_data, {"units": "m s**-1"}),
        },
        coords={"valid_time": hours, "pressure_level": levels, "latitude": lats, "longitude": lons},
    )
    ds_single = xr.Dataset(
        data_vars={
            "msl": (["valid_time", "latitude", "longitude"], msl_data, {"units": "Pa"}),
            "tcwv": (["valid_time", "latitude", "longitude"], tcwv_data, {"units": "kg m**-2"}),
        },
        coords={"valid_time": hours, "latitude": lats, "longitude": lons},
    )

    mapped = ERA5Adapter._convert_and_map_era5_variables(
        ds_press, ds_single, pressure_levels={"z": 500, "u": 850, "v": 850}
    )
    assert mapped["z500"].attrs["units"] == "gpm"
    assert mapped["msl"].attrs["units"] == "hPa"

    daily = ERA5Adapter.aggregate_to_daily(
        mapped, time_alignment="imd_window_03utc", cutoff_utc_hour=3
    )
    may2 = daily.sel(time="2020-05-02")
    assert float(may2["z500"].mean()) == pytest.approx(5850.0, abs=0.1)
    assert float(may2["msl"].mean()) == pytest.approx(1002.0, abs=0.05)
    assert float(may2["u850"].mean()) == pytest.approx(15.0, abs=0.05)
    assert float(may2["tcwv"].mean()) == pytest.approx(60.0, abs=0.05)
    assert np.all(np.diff(daily["lat"].values) > 0)


def test_observational_mode_prevents_synthetic_fallback(tmp_path):
    """Verify observational mode NEVER falls back to synthetic ERA5 or mixes real IMD with synthetic ERA5."""
    real_imd = xr.Dataset(
        data_vars={"rain": (["time", "lat", "lon"], np.ones((5, 2, 2)))},
        coords={
            "time": pd.date_range("2020-06-01", periods=5, freq="D"),
            "lat": [20.0, 20.5],
            "lon": [75.0, 75.5],
        },
        attrs={"is_synthetic": False},
    )

    # Local source missing -> must raise FileNotFoundError even if directory missing
    adapter = ERA5Adapter(
        data_dir=tmp_path / "missing_era5",
        icechunk_config=ERA5Config(source="local"),
        allow_synthetic_fallback=False,
    )
    with pytest.raises(FileNotFoundError):
        adapter.load_variables(rainfall_ds=real_imd)

    # Attempting to configure synthetic source against real IMD -> must raise DataValidationError
    adapter_mixed = ERA5Adapter(
        data_dir=tmp_path / "missing_era5",
        icechunk_config=ERA5Config(source="synthetic"),
        allow_synthetic_fallback=True,
    )
    with pytest.raises(DataValidationError):
        adapter_mixed.load_variables(rainfall_ds=real_imd)


def test_observational_configs_load_cleanly():
    """Verify observational data and experiment YAML schemas validate cleanly."""
    data_cfg = load_data_config("configs/data_observational.yaml")
    assert data_cfg.mode == "observational"
    assert data_cfg.temporal_scope.train_years == list(range(2001, 2018))
    assert data_cfg.temporal_scope.val_years == [2018, 2019, 2020]
    assert data_cfg.temporal_scope.test_years == [2021, 2022, 2023, 2024, 2025]

    exp_cfg = load_config("configs/observational_era5.yaml")
    assert exp_cfg.mode == "observational"
    assert exp_cfg.features.include_reanalysis_predictors is True


@pytest.mark.skipif(not IMD_DIR.is_dir(), reason="External IMD dataset directory not present")
def test_real_imd_2001_2025_loading_and_coverage():
    """Verify loading and auditing all 25 yearly IMD 0.25-deg files (2001-2025)."""
    years = list(range(2001, 2026))
    ds, yearly_records = load_imd_dataset(IMD_DIR, years=years)
    assert len(yearly_records) == 25
    assert ds.attrs.get("is_synthetic") is False
    assert ds.sizes["time"] == 9131  # 19*365 + 6*366 leap days

    audit = audit_imd_coverage(ds, expected_years=years, yearly_records=yearly_records)
    assert audit["passed"] is True
    assert audit["missing_years"] == []
    assert audit["missing_dates_count"] == 0
    assert audit["duplicate_timestamps"] == 0
    assert audit["leap_year_issues"] == []
    assert audit["target_region_audit"]["missing_nan_count"] == 0
    assert audit["target_region_audit"]["negative_invalid_count"] == 0


@pytest.mark.skipif(not IMD_DIR.is_dir(), reason="External IMD dataset directory not present")
def test_real_era5_icechunk_may_2020_smoke_and_alignment():
    """Smoke test: fetch May 2020 ERA5 from Icechunk, verify units, and align with real IMD May 2020."""
    ds_imd_2020 = load_imd_netcdf(IMD_DIR / "RF25_ind2020_rfp25.nc")
    ds_imd_ci = subset_spatial(ds_imd_2020, (18.0, 25.0, 73.0, 82.0))
    may_mask = pd.to_datetime(ds_imd_ci["time"].values).month == 5
    ds_imd_may2020 = ds_imd_ci.isel(time=may_mask)

    era5_cfg = ERA5Config(
        source="icechunk",
        months=[5],
        time_alignment="imd_window_03utc",
        cutoff_utc_hour=3,
    )
    adapter = ERA5Adapter(
        data_dir=EXTERNAL_DATASET_ROOT / "ERA5",
        icechunk_config=era5_cfg,
        allow_synthetic_fallback=False,
    )
    ds_era5_may = adapter.load_variables(
        rainfall_ds=ds_imd_may2020,
        years=[2020],
        months=[5],
        lat_bounds=(18.0, 25.0),
        lon_bounds=(73.0, 82.0),
    )

    assert ds_era5_may.attrs.get("is_synthetic") in (False, 0)
    audit = audit_era5_coverage(
        ds_era5_may,
        required_vars=("z500", "u850", "v850", "msl", "tcwv"),
        expected_years=[2020],
        expected_months=[5],
    )
    assert audit["passed"] is True
    assert ds_era5_may["z500"].attrs["units"] == "gpm"
    assert ds_era5_may["msl"].attrs["units"] == "hPa"
    np.testing.assert_allclose(ds_era5_may["lat"].values, ds_imd_may2020["lat"].values, atol=1e-6)
    np.testing.assert_allclose(ds_era5_may["lon"].values, ds_imd_may2020["lon"].values, atol=1e-6)
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(ds_era5_may["time"].values),
        pd.DatetimeIndex(ds_imd_may2020["time"].values),
    )

    # Verify compatibility with feature-engineering pipeline on May 2020
    df_smoke = build_tabular_feature_dataset(
        ds=ds_imd_may2020,
        era5_ds=ds_era5_may,
        monsoon_months=[5],
        target_within_season_only=True,
        missing_predictor_policy="drop",
    )
    assert len(df_smoke) > 0
    for col in ("era5_msl", "era5_tcwv", "era5_u850", "era5_v850", "era5_z500", "era5_wind_speed850"):
        assert col in df_smoke.columns
        assert not df_smoke[col].isna().any()
