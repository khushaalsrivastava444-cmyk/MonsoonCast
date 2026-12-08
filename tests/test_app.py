"""Smoke test: every Streamlit page renders without an exception on the serving files."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVING = ROOT / "artifacts" / "serving" / "model_bundle.joblib"
PAGES = [
    "app/streamlit_app.py",
    "app/pages/1_Rainfall_Explorer.py",
    "app/pages/2_Model_Comparison.py",
    "app/pages/3_Uncertainty_Analysis.py",
]

pytestmark = pytest.mark.skipif(not SERVING.exists(), reason="serving artifacts not built")


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
