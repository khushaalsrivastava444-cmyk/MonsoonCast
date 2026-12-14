"""Config, data loading and the 'never generate or substitute data' rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from monsooncast.config import (
    PROJECT_ROOT,
    DataConfig,
    Splits,
    load_data_config,
    load_experiment_config,
    resolve_dataset_root,
)
from monsooncast.data.era5 import ERA5_VARIABLES, load_era5, verify_era5_file
from monsooncast.data.imd import box_view, load_imd

# 20-21N, 75-76E at 0.25 deg = 5 x 5 box; with 2 buffer cells each side the file grid is 9 x 9.
SMALL = {"lat_min": 20.0, "lat_max": 21.0, "lon_min": 75.0, "lon_max": 76.0, "buffer_cells": 2}
LATS = np.arange(19.5, 21.51, 0.25)
LONS = np.arange(74.5, 76.51, 0.25)


def write_imd_file(imd_dir, year, values):
    """Write one IMD-layout file (RAINFALL, TIME, LATITUDE, LONGITUDE) holding the given array."""
    imd_dir.mkdir(parents=True, exist_ok=True)
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    xr.Dataset(
        {"RAINFALL": (("TIME", "LATITUDE", "LONGITUDE"), values.astype(np.float32))},
        coords={"TIME": times, "LATITUDE": LATS, "LONGITUDE": LONS},
    ).to_netcdf(imd_dir / f"RF25_ind{year}_rfp25.nc")


def constant_year(value=2.0, n_days=365):
    return np.full((n_days, len(LATS), len(LONS)), value)


def test_split_years_must_not_overlap():
    with pytest.raises(ValidationError):
        Splits(train=[2001, 2017], calibration=[2017, 2019], test=[2020, 2025])
    with pytest.raises(ValidationError):
        Splits(train=[2001, 2016], calibration=[2017, 2021], test=[2020, 2025])


def test_repository_configs_are_valid_and_chronological():
    cfg = load_data_config()
    s = cfg.splits
    assert max(s.years("train")) < min(s.years("calibration")) <= max(s.years("calibration")) < min(s.years("test"))
    assert s.years("test") == list(range(2020, 2026))
    a, b = load_experiment_config(experiment="A"), load_experiment_config(experiment="B")
    assert not a.features.use_era5 and b.features.use_era5
    assert a.models == b.models  # identical models: only the predictors differ


def test_dataset_root_env_var_and_default(monkeypatch, tmp_path):
    monkeypatch.setenv("MONSOONCAST_DATASET_ROOT", str(tmp_path))
    assert resolve_dataset_root() == tmp_path
    monkeypatch.delenv("MONSOONCAST_DATASET_ROOT")
    assert resolve_dataset_root() == PROJECT_ROOT / "DataSet Monssoncast"


def test_missing_dataset_is_a_clear_error_never_a_substitute(tmp_path):
    with pytest.raises(FileNotFoundError, match="never generates or substitutes data"):
        load_imd(DataConfig(), [2020], dataset_root=tmp_path / "nowhere")


def test_missing_year_file_is_an_error(tmp_path):
    write_imd_file(tmp_path / "IMD", 2001, constant_year())
    cfg = DataConfig.model_validate({"dataset_root": str(tmp_path), "domain": SMALL})
    with pytest.raises(FileNotFoundError, match="RF25_ind2002"):
        load_imd(cfg, [2001, 2002], dataset_root=tmp_path)


def test_missing_era5_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no fallback"):
        load_era5(tmp_path, [2020], "era5_daily_{year}.nc")


def test_imd_loader_masks_fill_values_and_cuts_buffered_box(tmp_path):
    values = constant_year(2.0)
    values[:, 0, 0] = -999.0  # IMD fill value (sea) in a buffer corner
    values[:, 0, 1] = -1.0  # any negative flag is missing too
    write_imd_file(tmp_path / "IMD", 2001, values)
    cfg = DataConfig.model_validate({"dataset_root": str(tmp_path), "domain": SMALL})
    rain, manifest = load_imd(cfg, [2001], dataset_root=tmp_path)
    assert len(manifest) == 1 and len(manifest[0]["sha256"]) == 64
    assert rain.dtype == np.float32 and rain.shape == (365, 9, 9)
    assert box_view(rain, cfg).shape[1:] == (5, 5)
    assert np.isnan(rain.values[:, 0, :2]).all()  # missing stays NaN, never 0
    assert (box_view(rain, cfg).values == 2.0).all()


def test_imd_loader_refuses_missing_values_inside_box(tmp_path):
    values = constant_year(2.0)
    values[10, 4, 4] = -999.0  # centre of the box
    write_imd_file(tmp_path / "IMD", 2001, values)
    cfg = DataConfig.model_validate({"dataset_root": str(tmp_path), "domain": SMALL})
    with pytest.raises(Exception, match="missing values inside the study box"):
        load_imd(cfg, [2001], dataset_root=tmp_path)


def test_imd_loader_refuses_wrong_day_count(tmp_path):
    imd_dir = tmp_path / "IMD"
    imd_dir.mkdir()
    times = pd.date_range("2001-01-01", "2001-12-30", freq="D")  # 364 days
    xr.Dataset(
        {"RAINFALL": (("TIME", "LATITUDE", "LONGITUDE"), np.ones((364, 9, 9), np.float32))},
        coords={"TIME": times, "LATITUDE": LATS, "LONGITUDE": LONS},
    ).to_netcdf(imd_dir / "RF25_ind2001_rfp25.nc")
    cfg = DataConfig.model_validate({"dataset_root": str(tmp_path), "domain": SMALL})
    with pytest.raises(Exception, match="expected 365"):
        load_imd(cfg, [2001], dataset_root=tmp_path)


# ---------------------------------------------------------------- real data (local only)

@pytest.mark.full_data
def test_real_imd_box_is_complete_1073_cells():
    cfg = load_data_config()
    rain, manifest = load_imd(cfg, [2020])
    box = box_view(rain, cfg)
    assert box.shape == (366, 29, 37)
    assert not np.isnan(box.values).any()
    assert np.nanmax(box.values) < 1000 and np.nanmin(box.values) >= 0
    assert manifest[0]["file"] == "RF25_ind2020_rfp25.nc"


@pytest.mark.full_data
def test_real_imd_files_cover_all_years_with_consistent_grid():
    cfg = load_data_config()
    rain, manifest = load_imd(cfg, cfg.all_years)
    assert [m["year"] for m in manifest] == list(range(2001, 2026))
    assert pd.DatetimeIndex(rain["time"].values).is_monotonic_increasing


@pytest.mark.full_data
def test_real_era5_file_is_valid_and_on_the_imd_grid():
    path = resolve_dataset_root() / "ERA5" / "era5_daily_2020.nc"
    if not path.is_file():
        pytest.skip("real ERA5 files not downloaded (scripts/download_era5.py)")
    cfg = load_data_config()
    verify_era5_file(path, 2020, cfg.era5.months, tuple(cfg.era5.lat_range), tuple(cfg.era5.lon_range))
    rain, _ = load_imd(cfg, [2020])
    era5 = xr.load_dataset(path)
    box = box_view(rain, cfg)
    sub = era5.sel(lat=box["lat"].values, lon=box["lon"].values, method="nearest", tolerance=1e-6)
    np.testing.assert_allclose(sub["lat"].values, box["lat"].values)
    assert set(ERA5_VARIABLES) <= set(era5.data_vars)
