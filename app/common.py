"""Shared loaders for the Streamlit pages. Everything comes from artifacts/serving/ (built by
scripts/build_serving.py), so the app shows exactly what the model bundle and evaluation recorded."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

SERVING = Path(__file__).resolve().parents[1] / "artifacts" / "serving"
EXPERIMENT_LABELS = {
    "A": "A — IMD antecedent rainfall (real-time usable)",
    "B": "B — IMD + ERA5 reanalysis (retrospective diagnostic)",
}
MODEL_LABELS = {
    "climatology": "Climatology (smoothed)",
    "persistence": "Persistence",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Hist. gradient boosting",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble",
}
BLUES = [[0, "#f4f9ff"], [0.25, "#b6d5f8"], [0.5, "#519ced"], [0.75, "#1b64be"], [1, "#0e3d7e"]]
DIVERGING = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def require_serving() -> None:
    if not (SERVING / "results_A.json").is_file():
        st.error("Serving files not found. Run `python scripts/run_experiment.py --experiment A` "
                 "and `python scripts/build_serving.py` first.")
        st.stop()


@st.cache_data
def experiments() -> list[str]:
    return [n for n in ("A", "B") if (SERVING / f"results_{n}.json").is_file()]


@st.cache_data
def results(name: str) -> dict:
    return json.loads((SERVING / f"results_{name}.json").read_text())


@st.cache_data
def importance(name: str) -> dict:
    return json.loads((SERVING / f"feature_importance_{name}.json").read_text())


@st.cache_data
def cell_bss(name: str) -> pd.DataFrame:
    return pd.read_csv(SERVING / f"cell_bss_{name}.csv")


@st.cache_data
def comparison() -> dict:
    p = SERVING / "comparison.json"
    return json.loads(p.read_text()) if p.is_file() else {}


@st.cache_data
def predictions() -> pd.DataFrame:
    df = pd.read_parquet(SERVING / "test_predictions.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def provenance_caption(name: str = "A") -> None:
    r = results(name)
    cov = r.get("coverage", {})
    st.caption(
        f"Data: {r['data_source']} · {cov.get('box_cells', 1073):,} cells (0.25°), Central India 18–25°N, 73–82°E · "
        f"train 2001–2016, calibration 2017–2019, test 2020–2025 · {r['label']}."
    )


def grid(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df.pivot(index="lat", columns="lon", values=value)
