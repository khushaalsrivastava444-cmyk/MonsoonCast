"""Checks on the REAL IMD/ERA5 files. Skipped automatically when the dataset is not present (e.g. CI)."""

from __future__ import annotations

import numpy as np
import pytest

from monsooncast.config import load_data_config, resolve_dataset_root
from monsooncast.data.era5 import ERA5_VARIABLES, verify_era5_file
from monsooncast.data.imd import box_view, load_imd

ROOT = resolve_dataset_root()
IMD_PRESENT = (ROOT / "IMD" / "RF25_ind2020_rfp25.nc").is_file()
ERA5_PRESENT = (ROOT / "ERA5" / "era5_daily_2020.nc").is_file()


@pytest.mark.skipif(not IMD_PRESENT, reason="real IMD data not available (set MONSOONCAST_DATASET_ROOT)")
def test_real_imd_box_is_complete_1073_cells():
    cfg = load_data_config()
    rain, manifest = load_imd(cfg, [2020])
    box = box_view(rain, cfg)
    assert box.shape == (366, 29, 37)
    assert not np.isnan(box.values).any()
    assert np.nanmax(box.values) < 1000 and np.nanmin(box.values) >= 0
    assert manifest[0]["file"] == "RF25_ind2020_rfp25.nc"


@pytest.mark.skipif(not (IMD_PRESENT and ERA5_PRESENT), reason="real ERA5 data not available")
def test_real_era5_file_is_valid_and_on_the_imd_grid():
    import xarray as xr

    cfg = load_data_config()
    path = ROOT / "ERA5" / "era5_daily_2020.nc"
    verify_era5_file(path, 2020, cfg.era5.months, tuple(cfg.era5.lat_range), tuple(cfg.era5.lon_range))
    rain, _ = load_imd(cfg, [2020])
    era5 = xr.load_dataset(path)
    box = box_view(rain, cfg)
    sub = era5.sel(lat=box["lat"].values, lon=box["lon"].values, method="nearest", tolerance=1e-6)
    np.testing.assert_allclose(sub["lat"].values, box["lat"].values)
    assert set(ERA5_VARIABLES) <= set(era5.data_vars)
