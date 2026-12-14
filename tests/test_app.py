"""The committed serving files: every Streamlit page renders, and no observed IMD rainfall is published."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVING = ROOT / "artifacts" / "serving"
PAGES = [
    "app/streamlit_app.py",
    "app/pages/1_Forecast_Explorer.py",
    "app/pages/2_Model_Comparison.py",
    "app/pages/3_Uncertainty_Analysis.py",
]
OBSERVED = {"rain_d0", "target_rain", "target_event", "rain", "observed"}


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_serving_files_hold_forecasts_and_scores_only():
    cols = set(pd.read_parquet(SERVING / "test_predictions.parquet").columns)
    assert cols == {"date", "lat", "lon", "p_climatology", "p_A", "spread_A", "p_B", "spread_B"}
    for csv in SERVING.glob("*.csv"):
        assert not OBSERVED & set(pd.read_csv(csv).columns), csv.name
    assert {p.suffix for p in SERVING.iterdir()} <= {".joblib", ".parquet", ".json", ".csv"}


def test_serving_provenance_is_real_data():
    prov = json.loads((SERVING / "provenance.json").read_text())
    assert prov["A"]["data_source"].startswith("IMD observed") and prov["A"]["imd_files"] == 25
    assert prov["A"]["splits"]["test"] == list(range(2020, 2026))
