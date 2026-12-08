"""Shared fixtures: a tiny synthetic IMD archive and small configs (no real data needed)."""

from __future__ import annotations

import pytest

from monsooncast.config import DataConfig, ExperimentConfig
from monsooncast.data.synthetic import write_synthetic_imd

YEARS = list(range(2001, 2007))


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset")
    write_synthetic_imd(root / "IMD", YEARS)
    return root


@pytest.fixture()
def data_cfg(synthetic_root) -> DataConfig:
    return DataConfig.model_validate({
        "dataset_root": str(synthetic_root),
        "domain": {"lat_min": 20.0, "lat_max": 21.0, "lon_min": 75.0, "lon_max": 76.0, "buffer_cells": 2},
        "splits": {"train": [2001, 2003], "calibration": [2004, 2004], "test": [2005, 2006]},
        "target": {"threshold_mm": 30.0, "lead_days": 1},
    })


@pytest.fixture()
def exp_cfg() -> ExperimentConfig:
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
