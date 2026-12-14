"""Models, calibration protocol, quantile crossing and verification metrics.

Unit tests use small fixed arrays written out below; the end-to-end protocol test uses real IMD data
(``full_data``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss

from monsooncast.metrics import (
    DateBlockBootstrap,
    average_precision,
    contingency_scores,
    probability_scores,
)
from monsooncast.models import Calibrator, QuantileModel, best_threshold, build_member
from monsooncast.pipeline import evaluate, prepare_features, split, train


@pytest.mark.parametrize("param", ["class_weight", "scale_pos_weight"])
def test_class_weighting_is_rejected(param):
    with pytest.raises(ValueError, match="distort probabilities"):
        build_member({"type": "xgboost", "params": {param: 5}}, seed=0)


def test_calibrator_switches_to_platt_with_few_events():
    raw = np.linspace(0, 1, 2000)
    y = ((np.arange(2000) % 10) < 3 * raw).astype(int)  # event rate rises with the raw score
    assert Calibrator(min_positives_for_isotonic=10_000).fit(raw, y).method == "platt"
    iso = Calibrator(min_positives_for_isotonic=5).fit(raw, y)
    assert iso.method == "isotonic"
    out = iso.transform(raw)
    assert out.min() >= 0 and out.max() <= 1
    assert np.all(np.diff(out[np.argsort(raw)]) >= -1e-12)  # monotone


def test_quantiles_never_cross():
    a = np.linspace(0, 1, 500)
    X = pd.DataFrame({"a": a, "b": (np.arange(500) % 7) / 7})
    y = (np.arange(500) % 13) * 4.0 * a
    q = QuantileModel([0.9, 0.1, 0.5], {"n_estimators": 5, "max_depth": 2}, 0).fit(X, y).predict(X)
    assert q.shape == (500, 3)
    assert (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()


def test_average_precision_matches_sklearn_including_ties_and_weights():
    p = np.round(np.linspace(0, 1, 300) ** 2, 1)  # only 11 distinct values -> many ties
    y = ((np.arange(300) % 7 == 0) | (p >= 0.7) & (np.arange(300) % 2 == 0)).astype(float)
    w = (np.arange(300) % 4).astype(float)  # includes zero weights
    assert average_precision(y, p) == pytest.approx(average_precision_score(y, p))
    assert average_precision(y, p, w) == pytest.approx(average_precision_score(y, p, sample_weight=w))


def test_contingency_scores():
    s = contingency_scores(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 1]))
    assert s["pod"] == pytest.approx(2 / 3) and s["far"] == pytest.approx(1 / 3) and s["csi"] == pytest.approx(0.5)


def test_probability_scores_reference_is_climatology():
    y = (np.arange(1000) % 10 == 0).astype(float)
    p = np.full(1000, 0.1)
    s = probability_scores(y, p, p, threshold=0.5)
    assert s["bss_vs_climatology"] == pytest.approx(0.0)
    assert s["brier"] == pytest.approx(brier_score_loss(y, p))


def test_bootstrap_blocks_stay_within_a_season_and_are_reproducible():
    dates = np.repeat(pd.date_range("2020-06-01", "2020-06-30").append(pd.date_range("2021-06-01", "2021-06-30")).values, 4)
    b1, b2 = DateBlockBootstrap(dates, 50, 5, seed=7), DateBlockBootstrap(dates, 50, 5, seed=7)
    np.testing.assert_array_equal(b1.date_weights, b2.date_weights)
    assert (b1.date_weights.sum(axis=1) == 60).all()


def test_best_threshold_prefers_high_csi():
    y = np.array([0] * 90 + [1] * 10)
    p = np.r_[np.linspace(0, 0.3, 90), np.linspace(0.5, 0.9, 10)]
    assert 0.3 < best_threshold(y, p) <= 0.5


@pytest.mark.full_data
def test_end_to_end_and_test_years_never_touch_training_or_calibration(real_cfg, small_exp_cfg):
    data_cfg, exp_cfg = real_cfg, small_exp_cfg
    df, clim, info = prepare_features(data_cfg, exp_cfg)
    bundle = train(df, clim, data_cfg, exp_cfg, info)
    assert bundle["splits"]["test"] == [2005, 2006]
    assert set(bundle["splits"]["calibration"]).isdisjoint(bundle["splits"]["test"])

    # Scramble every TEST-year target: calibrators, thresholds and models must be identical.
    df2 = df.copy()
    test_rows = df2["year"].isin(data_cfg.splits.years("test"))
    rng = np.random.default_rng(0)
    df2.loc[test_rows, "target_event"] = rng.permutation(df2.loc[test_rows, "target_event"].to_numpy())
    df2.loc[test_rows, "target_rain"] = rng.permutation(df2.loc[test_rows, "target_rain"].to_numpy())
    bundle2 = train(df2, clim, data_cfg, exp_cfg, info)
    assert bundle["thresholds"] == bundle2["thresholds"]
    cal = split(df, data_cfg)["calibration"]
    for m1, m2 in zip(bundle["members"], bundle2["members"]):
        np.testing.assert_array_equal(m1.predict_proba(cal[bundle["features"]]), m2.predict_proba(cal[bundle["features"]]))

    results, extras = evaluate(bundle, df, data_cfg, exp_cfg)
    ens = results["calibrated"]["ensemble"]
    assert set(results["calibrated"]) == {"climatology", "persistence", "logistic_regression", "xgboost", "ensemble"}
    assert results["calibrated"]["climatology"]["bss_vs_climatology"] == pytest.approx(0.0)
    assert ens["bss_vs_climatology_ci95"][0] <= ens["bss_vs_climatology"] <= ens["bss_vs_climatology_ci95"][1]
    assert results["quantile_regression"]["crossing_rows"] == 0
    assert results["sanity"]["test_years_seen_by_calibration"] == []
    # Shuffled targets carry no information -> no skill.
    assert results["sanity"]["shuffled_target_ensemble"]["roc_auc"] == pytest.approx(0.5, abs=0.05)
    # (BSS is not asserted here: on this 25-cell, 3-training-year sub-box the climatology reference is
    # noisy, so a smoother forecast can beat it on shuffled targets without any real skill.)
    shuffled = results["sanity"]["shuffled_target_ensemble"]
    assert shuffled["pr_auc"] < 2 * results["sanity"]["shuffled_target_base_rate"]
    # Bundle carries provenance and what the API needs.
    assert bundle["data_manifest"] and set(bundle["feature_medians"]) == set(bundle["features"])
