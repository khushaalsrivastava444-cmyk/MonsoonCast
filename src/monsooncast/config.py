"""Configuration management using Pydantic schemas and YAML parsing."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

# Repository root (src/monsooncast/config.py -> repo root). Relative dataset paths resolve here.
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


class SpatialBounds(BaseModel):
    lat_min: float = Field(default=18.0, ge=5.0, le=40.0)
    lat_max: float = Field(default=25.0, ge=5.0, le=40.0)
    lon_min: float = Field(default=73.0, ge=65.0, le=105.0)
    lon_max: float = Field(default=82.0, ge=65.0, le=105.0)


class TemporalScope(BaseModel):
    monsoon_months: list[int] = Field(default=[6, 7, 8, 9])
    train_years: list[int] = Field(default_factory=lambda: list(range(2010, 2019)))
    val_years: list[int] = Field(default_factory=lambda: [2019, 2020])
    test_years: list[int] = Field(default_factory=lambda: [2021, 2022, 2023])


class TargetConfig(BaseModel):
    lead_days: int = Field(default=1, ge=1)
    default_threshold: float = Field(default=50.0, gt=0.0)
    threshold_options: list[float] = Field(default=[35.5, 50.0, 64.5, 100.0])
    percentile_threshold: float = Field(default=95.0, ge=50.0, lt=100.0)


class IMDConfig(BaseModel):
    file_pattern: str = "data/raw/imd/rainfall_*.nc"
    subdir: str = "IMD"
    filename_template: str = "RF25_ind{year}_rfp25.nc"
    var_name: str = "rain"
    fill_value: float = -999.0
    units: str = "mm/day"


class ERA5Config(BaseModel):
    source: Literal["icechunk", "local", "synthetic"] = "local"
    bucket: str = "earthmover-icechunk-era5"
    prefix: str = "icechunkV2"
    region: str = "us-east-1"
    branch: str = "main"
    anonymous: bool = True
    pressure_group: str = "pressure/temporal"
    single_group: str = "single/temporal"
    pressure_vars: list[str] = Field(default_factory=lambda: ["z", "u", "v"])
    pressure_levels: dict[str, int] = Field(default_factory=lambda: {"z": 500, "u": 850, "v": 850})
    single_vars: list[str] = Field(default_factory=lambda: ["msl", "tcwv"])
    months: list[int] = Field(default_factory=lambda: [5, 6, 7, 8, 9, 10])
    cutoff_utc_hour: int = Field(default=3, ge=0, le=23)
    time_alignment: Literal["imd_window_03utc", "utc_daily_mean"] = "imd_window_03utc"
    subdir: str = "ERA5"
    cache_dir: str | None = None


class DataConfig(BaseModel):
    mode: Literal["synthetic", "observational"] = "synthetic"
    dataset_root: str | None = None
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"
    imd: IMDConfig = Field(default_factory=IMDConfig)
    era5: ERA5Config = Field(default_factory=ERA5Config)
    spatial_bounds: SpatialBounds = Field(default_factory=SpatialBounds)
    temporal_scope: TemporalScope = Field(default_factory=TemporalScope)
    target: TargetConfig = Field(default_factory=TargetConfig)

    def resolve_dataset_root(self, override: str | Path | None = None) -> Path:
        """Resolve external dataset root (CLI override > env var > YAML > default)."""
        return resolve_dataset_root(override, self.dataset_root)

    def resolve_imd_dir(self, dataset_root_override: str | Path | None = None) -> Path:
        """Resolve the IMD observational directory under the dataset root."""
        return self.resolve_dataset_root(dataset_root_override) / self.imd.subdir

    def resolve_era5_dir(self, dataset_root_override: str | Path | None = None) -> Path:
        """Resolve the ERA5 directory: era5.cache_dir if set, else <dataset_root>/ERA5."""
        if self.era5.cache_dir:
            return Path(self.era5.cache_dir)
        return self.resolve_dataset_root(dataset_root_override) / self.era5.subdir


class FeatureConfig(BaseModel):
    lags: list[int] = Field(default=[1, 2, 3, 7])
    rolling_sums: list[int] = Field(default=[3, 7])
    rolling_max: list[int] = Field(default=[7])
    rolling_mean: list[int] = Field(default=[7])
    include_spatial_neighbors: bool = True
    include_climatology: bool = True
    include_cyclical_calendar: bool = True
    include_reanalysis_predictors: bool = False


class ModelHyperparameters(BaseModel):
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class CalibrationConfig(BaseModel):
    enabled: bool = True
    method: str = "isotonic"  # 'platt' or 'isotonic'
    fit_partition: str = "val"


class EnsembleConfig(BaseModel):
    members: list[str] = Field(
        default=["logistic_regression", "random_forest", "xgboost_classifier"]
    )
    weighting_scheme: str = "val_optimized"  # 'equal', 'val_optimized'
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    quantile_regression: dict[str, Any] = Field(
        default_factory=lambda: {"enabled": True, "quantiles": [0.1, 0.5, 0.9]}
    )


class EvaluationConfig(BaseModel):
    metric_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    optimize_threshold_on_val: bool = True
    n_bootstrap_samples: int = Field(default=500, ge=10)


class ExperimentConfig(BaseModel):
    id: str = "monsooncast_default"
    description: str = "Default MonsoonCast Experiment"
    mode: Literal["synthetic", "observational"] = "synthetic"
    seed: int = 42
    data_config_path: str = "configs/data.yaml"
    processed_dir: str | None = None
    artifacts_dir: str | None = None
    metrics_dir: str | None = None
    data: DataConfig | None = None
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    reanalysis: dict[str, Any] = Field(default_factory=dict)
    models: dict[str, Any] = Field(default_factory=dict)
    ensemble: EnsembleConfig | None = None
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    def compute_hash(self) -> str:
        """Compute deterministic SHA-256 hash of the experiment parameters."""
        serialized = json.dumps(self.model_dump(), sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Safely load YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_data_config(path: str | Path = "configs/data.yaml") -> DataConfig:
    """Load and validate DataConfig from YAML."""
    raw = load_yaml(path)
    data_data = raw.get("data", raw)
    return DataConfig.model_validate(data_data)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load full ExperimentConfig with attached DataConfig and top-level sections."""
    raw = load_yaml(path)
    exp_raw = dict(raw.get("experiment", raw))

    # Merge top-level YAML sections (features, models, ensemble, evaluation, reanalysis, features)
    for section in ("features", "models", "ensemble", "evaluation", "reanalysis"):
        if section in raw and section not in exp_raw:
            exp_raw[section] = raw[section]

    exp = ExperimentConfig.model_validate(exp_raw)

    # Load attached data config if path is provided
    data_cfg_path = raw.get("data_config", exp.data_config_path)
    exp.data_config_path = str(data_cfg_path)
    if Path(data_cfg_path).exists():
        exp.data = load_data_config(data_cfg_path)
    elif exp.data is None:
        exp.data = DataConfig()

    if "mode" not in exp_raw and exp.data is not None:
        exp.mode = exp.data.mode

    return exp
