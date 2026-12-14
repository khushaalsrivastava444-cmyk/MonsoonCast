"""Shared test setup.

Two kinds of tests:
- unit tests: run everywhere (including CI) on small hand-written arrays defined in each test file
  and on the committed real-data serving bundle in artifacts/serving/;
- ``@pytest.mark.full_data`` tests: read the real IMD/ERA5 files from MONSOONCAST_DATASET_ROOT
  (default "DataSet Monssoncast/"). They are skipped when the data are absent, unless
  MONSOONCAST_REQUIRE_FULL_DATA=1 (set by scripts/check_real.py), in which case missing data is an error.
"""

from __future__ import annotations

import os

import pytest

from monsooncast.config import DataConfig, ExperimentConfig, resolve_dataset_root

DATASET_ROOT = resolve_dataset_root()
REAL_YEARS = list(range(2001, 2007))
IMD_PRESENT = all((DATASET_ROOT / "IMD" / f"RF25_ind{y}_rfp25.nc").is_file() for y in REAL_YEARS + [2020])
ERA5_PRESENT = (DATASET_ROOT / "ERA5" / "era5_daily_2020.nc").is_file()


def pytest_collection_modifyitems(config, items):
    if IMD_PRESENT:
        return
    if os.environ.get("MONSOONCAST_REQUIRE_FULL_DATA") == "1":
        raise pytest.UsageError(
            f"Real IMD data not found under {DATASET_ROOT}. Set MONSOONCAST_DATASET_ROOT to the folder "
            "that contains IMD/RF25_ind{year}_rfp25.nc."
        )
    skip = pytest.mark.skip(reason=f"real IMD data not found under {DATASET_ROOT} (full_data test)")
    for item in items:
        if "full_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture()
def real_cfg() -> DataConfig:
    """Real IMD files, cut to a 5 x 5-cell sub-box (20-21N, 75-76E) and six seasons to keep tests fast."""
    return DataConfig.model_validate({
        "dataset_root": str(DATASET_ROOT),
        "domain": {"lat_min": 20.0, "lat_max": 21.0, "lon_min": 75.0, "lon_max": 76.0, "buffer_cells": 2},
        "splits": {"train": [2001, 2003], "calibration": [2004, 2004], "test": [2005, 2006]},
        "target": {"threshold_mm": 50.0, "lead_days": 1},
    })


@pytest.fixture()
def small_exp_cfg() -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "name": "test",
        "models": {
            "logistic_regression": {"type": "logistic_regression", "params": {"max_iter": 500}},
            "xgboost": {"type": "xgboost", "params": {"n_estimators": 20, "max_depth": 3, "n_jobs": 1}},
        },
        "calibration": {"min_positives_for_isotonic": 50},
        "quantile_regression": {"enabled": True, "params": {"n_estimators": 10, "max_depth": 3}},
        "evaluation": {"n_bootstrap": 20, "permutation_rows": 500},
    })
