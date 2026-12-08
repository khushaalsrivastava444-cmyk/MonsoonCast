"""Config, data loading and the 'no synthetic fallback' rule."""

from __future__ import annotations

import numpy as np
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
from monsooncast.data.era5 import load_era5
from monsooncast.data.imd import box_view, load_imd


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


def test_missing_imd_raises_instead_of_synthetic_fallback(tmp_path):
    cfg = DataConfig(dataset_root=str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="no synthetic fallback"):
        load_imd(cfg, [2020])


def test_missing_era5_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no fallback"):
        load_era5(tmp_path, [2020], "era5_daily_{year}.nc")


def test_imd_loader_masks_fill_values_and_cuts_buffered_box(data_cfg):
    rain, manifest = load_imd(data_cfg, [2001, 2002])
    assert len(manifest) == 2 and all(len(m["sha256"]) == 64 for m in manifest)
    assert rain.dtype == np.float32
    # box 20-21N, 75-76E at 0.25 deg = 5 x 5, plus 2 buffer cells each side = 9 x 9
    assert rain.shape[1:] == (9, 9)
    assert box_view(rain, data_cfg).shape[1:] == (5, 5)
    # the -999 "sea" corner cell is NaN, never 0
    assert np.isnan(rain.values[:, 0, 0]).all()
    assert not np.isnan(box_view(rain, data_cfg).values).any()


def test_imd_loader_refuses_missing_values_inside_box(tmp_path, data_cfg):
    from monsooncast.data.synthetic import write_synthetic_imd

    write_synthetic_imd(tmp_path / "IMD", [2001])
    path = tmp_path / "IMD" / "RF25_ind2001_rfp25.nc"
    ds = xr.load_dataset(path)
    ds["RAINFALL"].values[10, 4, 4] = -999.0  # inside the box
    ds.to_netcdf(path)
    cfg = data_cfg.model_copy(update={"dataset_root": str(tmp_path)})
    with pytest.raises(Exception, match="missing values inside the study box"):
        load_imd(cfg, [2001])
