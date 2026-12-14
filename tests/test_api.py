"""API tests on the committed real-data serving bundle (artifacts/serving/model_bundle.joblib)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api.main as api

pytestmark = pytest.mark.skipif(not api.BUNDLE_PATH.is_file(), reason="serving bundle not built (scripts/build_serving.py)")


@pytest.fixture()
def client():
    api.bundle.cache_clear()
    yield TestClient(api.app)
    api.bundle.cache_clear()


def test_health_reports_real_data_provenance(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    prov = r["provenance"]
    assert prov["data_source"].startswith("IMD observed")
    assert prov["splits"] == {"train": list(range(2001, 2017)), "calibration": [2017, 2018, 2019], "test": list(range(2020, 2026))}
    assert prov["experiment"] in ("A", "B") and prov["trained"] and prov["data_files"] == 25


def test_predict_imputes_training_medians_and_reports_them(client):
    info = client.get("/info").json()
    r = client.post("/predict", json={"samples": [{"rain_d0": 80.0, "rain_d1": 40.0}, {"rain_d0": 0.0}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["probability"]) == 2 and all(0 <= p <= 1 for p in body["probability"])
    assert "rain_sum7d" in body["imputed_with_training_median"][0]
    assert "rain_d0" not in body["imputed_with_training_median"][1]
    assert set(info["features"]) >= {"rain_d0", "clim_event_freq"}
    q = body["rain_quantiles_mm"]
    assert all(a <= b <= c for a, b, c in zip(q["q10"], q["q50"], q["q90"]))


@pytest.mark.parametrize("sample", [
    {"rain_d1": 1.0},                # rain_d0 required
    {"rain_d0": -5.0},               # negative rain
    {"rain_d0": 1.0, "bogus": 2.0},  # unknown feature
    {"rain_d0": 1.0, "doy_sin": 3.0},
])
def test_predict_rejects_invalid_input(client, sample):
    assert client.post("/predict", json={"samples": [sample]}).status_code == 422


def test_missing_bundle_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE_PATH", tmp_path / "missing.joblib")
    api.bundle.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "unavailable"
    r = c.post("/predict", json={"samples": [{"rain_d0": 1.0}]})
    assert r.status_code == 503 and "build_serving" in r.text
    api.bundle.cache_clear()
