"""Models: two baselines, configurable ML members, calibration, the ensemble and quantiles.

Protocol (see docs/methodology.md):
1. Members are fitted on TRAIN years only, without class weights (no class_weight="balanced",
   no scale_pos_weight) so their raw scores are not artificially inflated.
2. On CALIBRATION years only: each member gets a calibrator (isotonic, or Platt scaling if
   there are few events) and a decision threshold (max CSI).
3. Ensemble = simple average of the CALIBRATED member probabilities (no fitted weights);
   its threshold is also chosen on calibration years.
4. Test years are used once, by scripts/evaluate.py.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from monsooncast.features import SmoothedClimatology

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------- baselines


class ClimatologyBaseline:
    """P(event) = smoothed training-years event frequency for the cell and target calendar day."""

    name = "climatology"

    def __init__(self, climatology: SmoothedClimatology):
        self.clim = climatology
        lat_index = {round(float(v), 4): i for i, v in enumerate(climatology.lat)}
        lon_index = {round(float(v), 4): i for i, v in enumerate(climatology.lon)}
        self._lat_index, self._lon_index = lat_index, lon_index

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        # Vectorised lookup: (month-day index, lat index, lon index) for every row.
        key_idx = self.clim._key_index(
            (pd.DatetimeIndex(df["target_date"]).month * 100 + pd.DatetimeIndex(df["target_date"]).day).to_numpy()
        )
        i = df["lat"].round(4).map(self._lat_index).to_numpy()
        j = df["lon"].round(4).map(self._lon_index).to_numpy()
        if np.isnan(i.astype(float)).any() or np.isnan(j.astype(float)).any():
            raise KeyError("Row coordinates are not on the climatology grid.")
        return self.clim.event_freq[key_idx, i.astype(int), j.astype(int)].astype(np.float64)


class PersistenceBaseline:
    """P(event at t+1 | event on t) and P(event at t+1 | no event on t), estimated on train.

    "Event on t" uses the same (per-row) threshold as the target, `event_threshold`.
    """

    name = "persistence"

    def __init__(self):
        self.p_wet = self.p_dry = np.nan

    @staticmethod
    def _event_today(df: pd.DataFrame) -> np.ndarray:
        return df["rain_d0"].to_numpy() >= df["event_threshold"].to_numpy()

    def fit(self, df: pd.DataFrame) -> PersistenceBaseline:
        wet = self._event_today(df)
        y = df["target_event"].to_numpy()
        self.p_wet, self.p_dry = float(y[wet].mean()), float(y[~wet].mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.where(self._event_today(df), self.p_wet, self.p_dry)


# ----------------------------------------------------------------------------- ML members

MODEL_TYPES = {
    "logistic_regression": lambda p, seed: make_pipeline(StandardScaler(), LogisticRegression(**p)),
    "random_forest": lambda p, seed: RandomForestClassifier(random_state=seed, **p),
    "hist_gradient_boosting": lambda p, seed: HistGradientBoostingClassifier(random_state=seed, **p),
    "xgboost": lambda p, seed: XGBClassifier(random_state=seed, **p),
}
FORBIDDEN_PARAMS = {"class_weight", "scale_pos_weight"}


def build_member(spec: dict[str, Any], seed: int):
    """Create an unfitted estimator from {"type": ..., "params": {...}} (all values from the YAML)."""
    params = dict(spec.get("params", {}))
    bad = FORBIDDEN_PARAMS & set(params)
    if bad:
        raise ValueError(f"{sorted(bad)} distort probabilities; handle imbalance via calibration + threshold.")
    if spec["type"] not in MODEL_TYPES:
        raise ValueError(f"Unknown model type {spec['type']}; choose from {sorted(MODEL_TYPES)}")
    return MODEL_TYPES[spec["type"]](params, seed)


def raw_proba(estimator, X: pd.DataFrame) -> np.ndarray:
    return estimator.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------- calibration


class Calibrator:
    """Maps a raw score to a calibrated probability. Isotonic, or Platt (logistic on logit) if few events."""

    def __init__(self, min_positives_for_isotonic: int = 500):
        self.min_positives = min_positives_for_isotonic
        self.method = ""
        self.model = None

    def fit(self, raw: np.ndarray, y: np.ndarray) -> Calibrator:
        if int(y.sum()) >= self.min_positives:
            self.method = "isotonic"
            self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)
        else:
            self.method = "platt"
            self.model = LogisticRegression().fit(_logit(raw)[:, None], y)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        if self.method == "isotonic":
            return self.model.predict(raw)
        return self.model.predict_proba(_logit(raw)[:, None])[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def best_threshold(y: np.ndarray, prob: np.ndarray, metric: str = "csi") -> float:
    """Probability threshold that maximises CSI (or ETS) -- chosen on calibration years only."""
    from monsooncast.metrics import contingency_scores

    grid = np.unique(np.round(np.quantile(prob, np.linspace(0.50, 0.999, 250)), 4))
    grid = grid[(grid > 0) & (grid < 1)]
    if len(grid) == 0:
        return 0.5
    scores = [contingency_scores(y, prob >= g)[metric] for g in grid]
    return float(grid[int(np.nanargmax(scores))])


# ----------------------------------------------------------------------------- ensemble + bundle


class CalibratedMember:
    """A fitted estimator plus its calibrator and threshold (both from calibration years)."""

    def __init__(self, name: str, estimator, calibrator: Calibrator, threshold: float):
        self.name, self.estimator, self.calibrator, self.threshold = name, estimator, calibrator, threshold

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return raw_proba(self.estimator, X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(self.predict_raw(X))


class Ensemble:
    """Simple average of calibrated member probabilities; spread = std across members."""

    name = "ensemble"

    def __init__(self, members: list[CalibratedMember], threshold: float = 0.5):
        self.members, self.threshold = members, threshold

    def member_probs(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        return {m.name: m.predict_proba(X) for m in self.members}

    def predict_proba(self, X: pd.DataFrame, member_probs: dict[str, np.ndarray] | None = None) -> np.ndarray:
        probs = member_probs or self.member_probs(X)
        return np.mean(np.column_stack(list(probs.values())), axis=1)


class QuantileModel:
    """XGBoost quantile regression of next-day rain (mm). Quantiles are sorted per row (no crossing)."""

    def __init__(self, quantiles: list[float], params: dict[str, Any], seed: int):
        self.quantiles = sorted(quantiles)
        self.models = [
            XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, random_state=seed, **params)
            for q in self.quantiles
        ]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> QuantileModel:
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_quantiles) array, non-negative and non-decreasing along quantiles."""
        pred = np.column_stack([m.predict(X) for m in self.models])
        return np.sort(np.clip(pred, 0.0, None), axis=1)
