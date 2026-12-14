"""Configuration: two YAML files validated with Pydantic.

- configs/data.yaml        -> DataConfig       (where the real data is, domain, splits, target)
- configs/experiment.yaml  -> ExperimentConfig (features, models, calibration, evaluation)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

# Repository root (src/monsooncast/config.py -> repo root). Relative paths resolve here.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT_ENV_VAR = "MONSOONCAST_DATASET_ROOT"
DEFAULT_DATASET_ROOT = "DataSet Monssoncast"


def resolve_dataset_root(override: str | Path | None = None, config_value: str | None = None) -> Path:
    """Resolve the external raw-data root directory.

    Priority: explicit override (CLI flag) > MONSOONCAST_DATASET_ROOT env var >
    config value > "./DataSet Monssoncast". Relative paths are resolved against
    the repository root so results do not depend on the current working directory.
    """
    raw_root = override or os.environ.get(DATASET_ROOT_ENV_VAR) or config_value or DEFAULT_DATASET_ROOT
    root = Path(raw_root).expanduser()
    return root if root.is_absolute() else PROJECT_ROOT / root


def project_path(path: str | Path) -> Path:
    """Resolve a repo-relative path (e.g. 'artifacts/A') against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- data.yaml


class Domain(BaseModel):
    lat_min: float = 18.0
    lat_max: float = 25.0
    lon_min: float = 73.0
    lon_max: float = 82.0
    resolution: float = 0.25
    # Extra grid cells loaded around the box so 3x3/5x5 neighbourhoods use real neighbours.
    buffer_cells: int = Field(default=2, ge=0)


class IMDConfig(BaseModel):
    subdir: str = "IMD"
    filename_template: str = "RF25_ind{year}_rfp25.nc"
    fill_value: float = -999.0


class ERA5Config(BaseModel):
    subdir: str = "ERA5"
    filename_template: str = "era5_daily_{year}.nc"
    bucket: str = "earthmover-icechunk-era5"
    prefix: str = "icechunkV2"
    region: str = "us-east-1"
    months: list[int] = Field(default_factory=lambda: [5, 6, 7, 8, 9, 10])
    lat_range: list[float] = Field(default_factory=lambda: [17.0, 26.0])
    lon_range: list[float] = Field(default_factory=lambda: [72.0, 83.0])


class Splits(BaseModel):
    """Inclusive [first, last] year ranges. Chronological and non-overlapping."""

    train: list[int] = Field(default_factory=lambda: [2001, 2016])
    calibration: list[int] = Field(default_factory=lambda: [2017, 2019])
    test: list[int] = Field(default_factory=lambda: [2020, 2025])

    @model_validator(mode="after")
    def _check(self) -> Splits:
        for name in ("train", "calibration", "test"):
            rng = getattr(self, name)
            if len(rng) != 2 or rng[0] > rng[1]:
                raise ValueError(f"splits.{name} must be [first_year, last_year], got {rng}")
        if not (self.train[1] < self.calibration[0] and self.calibration[1] < self.test[0]):
            raise ValueError("Splits must be chronological and non-overlapping: train < calibration < test")
        return self

    def years(self, name: str) -> list[int]:
        first, last = getattr(self, name)
        return list(range(first, last + 1))


class TargetConfig(BaseModel):
    threshold_mm: float = Field(default=50.0, gt=0.0)
    # If set, an event is rain >= this per-cell percentile of JJAS daily rain in the TRAINING years
    # (overrides threshold_mm). Used for the sensitivity analysis.
    percentile: float | None = Field(default=None, gt=0.0, lt=100.0)
    lead_days: int = Field(default=1, ge=1)


class DataConfig(BaseModel):
    dataset_root: str | None = None
    processed_dir: str = "data/processed"
    domain: Domain = Field(default_factory=Domain)
    season_months: list[int] = Field(default_factory=lambda: [6, 7, 8, 9])
    imd: IMDConfig = Field(default_factory=IMDConfig)
    era5: ERA5Config = Field(default_factory=ERA5Config)
    splits: Splits = Field(default_factory=Splits)
    target: TargetConfig = Field(default_factory=TargetConfig)

    @property
    def all_years(self) -> list[int]:
        return list(range(self.splits.train[0], self.splits.test[1] + 1))

    def resolve_dataset_root(self, override: str | Path | None = None) -> Path:
        return resolve_dataset_root(override, self.dataset_root)

    def resolve_imd_dir(self, override: str | Path | None = None) -> Path:
        return self.resolve_dataset_root(override) / self.imd.subdir

    def resolve_era5_dir(self, override: str | Path | None = None) -> Path:
        return self.resolve_dataset_root(override) / self.era5.subdir


# --------------------------------------------------------------------------- experiment.yaml


class FeatureConfig(BaseModel):
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3])  # rain on t-1, t-2, t-3 (t itself always included)
    rolling_sums: list[int] = Field(default_factory=lambda: [3, 7, 15])
    rolling_max: list[int] = Field(default_factory=lambda: [7])
    spatial_windows: list[int] = Field(default_factory=lambda: [3, 5])
    climatology_half_window_days: int = Field(default=7, ge=0)
    use_era5: bool = False


class CalibrationConfig(BaseModel):
    # isotonic when the calibration years contain at least this many events, else Platt scaling
    min_positives_for_isotonic: int = 500
    threshold_metric: str = "csi"


class QuantileConfig(BaseModel):
    enabled: bool = True
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    train_fraction: float = Field(default=1.0, gt=0.0, le=1.0)  # random share of training rows used (speed)
    params: dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    n_bootstrap: int = Field(default=500, ge=10)
    block_days: int = Field(default=5, ge=1)
    n_reliability_bins: int = 10
    permutation_rows: int = 200_000


class ExperimentConfig(BaseModel):
    name: str = "A"
    description: str = ""
    seed: int = 42
    output_dir: str = "artifacts"
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    # member name -> {"type": ..., "params": {...}}; every hyperparameter lives in the YAML.
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    quantile_regression: QuantileConfig = Field(default_factory=QuantileConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @property
    def run_dir(self) -> Path:
        return project_path(self.output_dir) / f"experiment_{self.name}"


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_data_config(path: str | Path = "configs/data.yaml") -> DataConfig:
    return DataConfig.model_validate(load_yaml(path))


def load_experiment_config(path: str | Path = "configs/experiment.yaml", experiment: str = "A") -> ExperimentConfig:
    """Load the shared experiment settings and apply the overrides of one named experiment."""
    raw = load_yaml(path)
    variants = raw.pop("experiments", {})
    if experiment not in variants:
        raise KeyError(f"Unknown experiment '{experiment}'. Defined: {sorted(variants)}")
    merged = _deep_merge(raw, variants[experiment] or {})
    merged["name"] = experiment
    return ExperimentConfig.model_validate(merged)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
