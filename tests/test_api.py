"""API tests on a bundle trained from the synthetic fixture (no real data needed)."""

from __future__ import annotations

import joblib
import pytest
from fastapi.testclient import TestClient

import api.main as api
from monsooncast.pipeline import prepare_features, train


@pytest.fixture()
def client(tmp_path, monkeypatch, data_cfg, exp_cfg):
    df, clim, info = prepare_features(data_cfg, exp_cfg)
    bundle = train(df, clim, data_cfg, exp_cfg, info)
    path = tmp_path / "model_bundle.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setattr(api, "BUNDLE_PATH", path)
    api.bundle.cache_clear()
    yield TestClient(api.app)
    api.bundle.cache_clear()


def test_health_reports_provenance_from_bundle(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert r["provenance"]["data_source"].startswith("IMD observed")
    assert r["provenance"]["splits"]["test"] == [2005, 2006]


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


@pytest.mark.parametrize("sample, status", [
    ({"rain_d1": 1.0}, 422),               # rain_d0 required
    ({"rain_d0": -5.0}, 422),              # negative rain
    ({"rain_d0": 1.0, "bogus": 2.0}, 422),  # unknown feature
    ({"rain_d0": 1.0, "doy_sin": 3.0}, 422),
])
def test_predict_rejects_invalid_input(client, sample, status):
    assert client.post("/predict", json={"samples": [sample]}).status_code == status


def test_health_without_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE_PATH", tmp_path / "missing.joblib")
    api.bundle.cache_clear()
    r = TestClient(api.app).get("/health").json()
    assert r["status"] == "unavailable"
    api.bundle.cache_clear()
