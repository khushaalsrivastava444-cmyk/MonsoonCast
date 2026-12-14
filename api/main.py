"""MonsoonCast API: next-day extreme-rainfall probability for one or more grid-cell feature rows.

Serves the Experiment A model (IMD antecedent rainfall only; usable in real time).
Everything it reports about data and skill is read from the serving bundle built by
scripts/build_serving.py -- not inferred from which folders exist.
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the bundle unpickles monsooncast classes (works without `pip install -e .`)
BUNDLE_PATH = ROOT / "artifacts" / "serving" / "model_bundle.joblib"

app = FastAPI(
    title="MonsoonCast API",
    description="Calibrated probability that next-day rainfall >= 50 mm in a 0.25° cell of the Central India "
    "core monsoon zone (JJAS). Trained and evaluated on IMD observed gridded rainfall. Research project, not an "
    "operational forecast.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def bundle() -> dict[str, Any]:
    if not BUNDLE_PATH.is_file():
        raise HTTPException(503, f"Serving bundle missing ({BUNDLE_PATH.name}); run scripts/build_serving.py.")
    return joblib.load(BUNDLE_PATH)


def provenance(b: dict[str, Any]) -> dict[str, Any]:
    return {
        "data_source": b["data_source"],
        "experiment": b["experiment"],
        "label": b["label"],
        "splits": b["splits"],
        "target": b["target"],
        "domain": b["domain"],
        "trained": b["created"],
        "data_files": len(b.get("data_manifest", [])),
    }


# Physical bounds used to reject impossible inputs (training ranges only produce warnings).
BOUNDS = {"doy_sin": (-1.0, 1.0), "doy_cos": (-1.0, 1.0), "clim_event_freq": (0.0, 1.0)}
RAIN_MAX = 5000.0  # mm (15-day sums can be large; anything above this is an input error)


class PredictRequest(BaseModel):
    samples: list[dict[str, float]] = Field(..., min_length=1, max_length=5000, description=(
        "Feature rows (name -> value). `rain_d0` (rain on the issue day, mm) is required; other missing "
        "features are filled with training medians and listed in `imputed`. See GET /info for names."
    ))

    @field_validator("samples")
    @classmethod
    def _finite(cls, rows: list[dict[str, float]]) -> list[dict[str, float]]:
        for i, row in enumerate(rows):
            for k, v in row.items():
                if not math.isfinite(v):
                    raise ValueError(f"samples[{i}].{k} is not a finite number")
        return rows


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": "MonsoonCast API", "docs": "/docs", "health": "/health", "info": "/info", "predict": "POST /predict"}


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        b = bundle()
    except HTTPException as exc:
        return {"status": "unavailable", "detail": exc.detail}
    return {"status": "ok", "model_loaded": True, "provenance": provenance(b)}


@app.get("/info")
def info() -> dict[str, Any]:
    b = bundle()
    return {
        "provenance": provenance(b),
        "features": {f: {"training_median": b["feature_medians"][f], "training_range": b["feature_ranges"][f]} for f in b["features"]},
        "members": [m.name for m in b["members"]],
        "calibration_methods": b["calibration_methods"],
        "decision_threshold_ensemble": b["ensemble"].threshold,
        "test_scores": b.get("test_summary", {}),
        "data_manifest": b.get("data_manifest", []),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    b = bundle()
    features = b["features"]
    rows, imputed, warnings = [], [], []
    for i, sample in enumerate(req.samples):
        unknown = set(sample) - set(features)
        if unknown:
            raise HTTPException(422, f"samples[{i}]: unknown feature(s) {sorted(unknown)}")
        if "rain_d0" not in sample:
            raise HTTPException(422, f"samples[{i}]: rain_d0 (rain on the issue day, mm) is required")
        for k, v in sample.items():
            lo, hi = BOUNDS.get(k, (0.0, RAIN_MAX))
            if not lo <= v <= hi:
                raise HTTPException(422, f"samples[{i}].{k}={v} outside the physical range [{lo}, {hi}]")
            t_lo, t_hi = b["feature_ranges"][k]
            if not t_lo <= v <= t_hi:
                warnings.append(f"samples[{i}].{k}={v} is outside the training range [{t_lo:.3g}, {t_hi:.3g}]")
        missing = [f for f in features if f not in sample]
        imputed.append(missing)
        rows.append({f: sample.get(f, b["feature_medians"][f]) for f in features})
    X = pd.DataFrame(rows, columns=features).astype(np.float32)

    ensemble = b["ensemble"]
    members = ensemble.member_probs(X)
    prob = ensemble.predict_proba(X, members)
    out: dict[str, Any] = {
        "probability": [round(float(p), 5) for p in prob],
        "heavy_rain_expected": [bool(p >= ensemble.threshold) for p in prob],
        "decision_threshold": ensemble.threshold,
        "member_probabilities": {k: [round(float(p), 5) for p in v] for k, v in members.items()},
        "member_spread": [round(float(s), 5) for s in np.std(np.column_stack(list(members.values())), axis=1)],
        "imputed_with_training_median": imputed,
        "warnings": warnings,
        "provenance": provenance(b),
    }
    if b.get("quantile_model") is not None:
        q = b["quantile_model"].predict(X)
        out["rain_quantiles_mm"] = {f"q{int(round(qq * 100))}": [round(float(v), 2) for v in q[:, j]] for j, qq in enumerate(b["quantile_model"].quantiles)}
    return out
