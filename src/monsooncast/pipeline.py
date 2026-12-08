"""End-to-end steps used by the scripts (and by the tests on a synthetic fixture).

prepare_features -> train -> evaluate
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from monsooncast.config import DataConfig, ExperimentConfig
from monsooncast.data.imd import box_view, coverage_summary, load_imd
from monsooncast.features import SmoothedClimatology, build_features, feature_columns
from monsooncast.metrics import DateBlockBootstrap, brier, ci, probability_scores
from monsooncast.models import (
    CalibratedMember,
    Calibrator,
    ClimatologyBaseline,
    Ensemble,
    PersistenceBaseline,
    QuantileModel,
    best_threshold,
    build_member,
)

logger = logging.getLogger(__name__)
DATA_SOURCE = "IMD observed 0.25° daily gridded rainfall"


# ----------------------------------------------------------------------------- features


def prepare_features(
    data_cfg: DataConfig,
    exp_cfg: ExperimentConfig,
    dataset_root: str | Path | None = None,
    rain: xr.DataArray | None = None,
    manifest: list[dict[str, Any]] | None = None,
    era5: xr.Dataset | None = None,
) -> tuple[pd.DataFrame, SmoothedClimatology, dict[str, Any]]:
    """Load IMD (+ ERA5 for B), fit the training climatology, and build the feature table."""
    if rain is None:
        # One year before the first training year is not available (2001 is the first file);
        # issue days start on 1 June so 15-day windows only need May of the same year.
        rain, manifest = load_imd(data_cfg, data_cfg.all_years, dataset_root)
    train_years = data_cfg.splits.years("train")
    threshold = event_threshold_grid(rain, data_cfg)
    clim = SmoothedClimatology(exp_cfg.features.climatology_half_window_days, threshold)
    clim.fit(box_view(rain, data_cfg), train_years)

    if exp_cfg.features.use_era5 and era5 is None:
        from monsooncast.data.era5 import load_era5

        era5 = load_era5(data_cfg.resolve_era5_dir(dataset_root), data_cfg.all_years, data_cfg.era5.filename_template)
    t0 = time.time()
    df = build_features(rain, data_cfg, exp_cfg.features, clim, era5=era5, years=data_cfg.all_years, event_threshold=threshold)
    info = {
        "data_source": DATA_SOURCE + (" + ERA5 reanalysis (UTC day t-1)" if exp_cfg.features.use_era5 else ""),
        "imd_manifest": manifest or [],
        "coverage": coverage_summary(rain, data_cfg, manifest or []),
        "feature_build_seconds": round(time.time() - t0, 1),
    }
    if exp_cfg.features.use_era5:
        info["era5_files"] = [data_cfg.era5.filename_template.format(year=y) for y in data_cfg.all_years]
    return df, clim, info


def event_threshold_grid(rain: xr.DataArray, data_cfg: DataConfig) -> np.ndarray:
    """(lat, lon) event threshold in mm: fixed threshold_mm, or a per-cell percentile of JJAS
    daily rain computed on the TRAINING years only."""
    box = box_view(rain, data_cfg)
    shape = (box.sizes["lat"], box.sizes["lon"])
    pct = data_cfg.target.percentile
    if pct is None:
        return np.full(shape, data_cfg.target.threshold_mm, np.float32)
    t = box["time"].dt
    train = box.sel(time=t.year.isin(data_cfg.splits.years("train")) & t.month.isin(data_cfg.season_months))
    return np.percentile(train.values, pct, axis=0).astype(np.float32)


def split(df: pd.DataFrame, data_cfg: DataConfig) -> dict[str, pd.DataFrame]:
    out = {name: df[df["year"].isin(data_cfg.splits.years(name))] for name in ("train", "calibration", "test")}
    for name, part in out.items():
        if part.empty:
            raise ValueError(f"Split '{name}' is empty.")
    return out


# ----------------------------------------------------------------------------- training


def train(
    df: pd.DataFrame,
    clim: SmoothedClimatology,
    data_cfg: DataConfig,
    exp_cfg: ExperimentConfig,
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit members on train years; calibrators + thresholds on calibration years. Returns the bundle."""
    np.random.seed(exp_cfg.seed)
    parts = split(df, data_cfg)
    tr, cal = parts["train"], parts["calibration"]
    features = feature_columns(df)
    X_tr, y_tr = tr[features], tr["target_event"].to_numpy()
    X_cal, y_cal = cal[features], cal["target_event"].to_numpy()
    logger.info(f"Train {len(tr):,} rows ({y_tr.mean():.4f} events), calibration {len(cal):,} rows ({y_cal.mean():.4f})")

    members, timings, uncalibrated_cal = [], {}, {}
    for name, spec in exp_cfg.models.items():
        t0 = time.time()
        est = build_member(spec, exp_cfg.seed).fit(X_tr, y_tr)
        raw_cal = est.predict_proba(X_cal)[:, 1]
        calibrator = Calibrator(exp_cfg.calibration.min_positives_for_isotonic).fit(raw_cal, y_cal)
        p_cal = calibrator.transform(raw_cal)
        thr = best_threshold(y_cal, p_cal, exp_cfg.calibration.threshold_metric)
        members.append(CalibratedMember(name, est, calibrator, thr))
        timings[name] = round(time.time() - t0, 1)
        uncalibrated_cal[name] = raw_cal
        logger.info(f"{name}: fitted in {timings[name]}s, calibrator={calibrator.method}, threshold={thr:.3f}")

    ensemble = Ensemble(members)
    ensemble.threshold = best_threshold(y_cal, ensemble.predict_proba(X_cal), exp_cfg.calibration.threshold_metric)

    persistence = PersistenceBaseline().fit(tr)
    clim_model = ClimatologyBaseline(clim)
    baseline_thresholds = {
        "climatology": best_threshold(y_cal, clim_model.predict_proba(cal), exp_cfg.calibration.threshold_metric),
        "persistence": best_threshold(y_cal, persistence.predict_proba(cal), exp_cfg.calibration.threshold_metric),
    }

    quantile = None
    if exp_cfg.quantile_regression.enabled:
        t0 = time.time()
        quantile = QuantileModel(exp_cfg.quantile_regression.quantiles, exp_cfg.quantile_regression.params, exp_cfg.seed)
        q_rows = tr.sample(frac=exp_cfg.quantile_regression.train_fraction, random_state=exp_cfg.seed)
        quantile.fit(q_rows[features], q_rows["target_rain"].to_numpy())
        timings["quantile_regression"] = round(time.time() - t0, 1)

    bundle = {
        "experiment": exp_cfg.name,
        "description": exp_cfg.description,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "data_source": (info or {}).get("data_source", DATA_SOURCE),
        "label": "retrospective reanalysis diagnostic" if exp_cfg.features.use_era5 else "antecedent observed rainfall",
        "target": {"threshold_mm": data_cfg.target.threshold_mm, "percentile": data_cfg.target.percentile, "lead_days": data_cfg.target.lead_days},
        "domain": data_cfg.domain.model_dump(),
        "splits": {k: data_cfg.splits.years(k) for k in ("train", "calibration", "test")},
        "features": features,
        "feature_medians": {c: float(np.median(X_tr[c])) for c in features},
        "feature_ranges": {c: [float(X_tr[c].min()), float(X_tr[c].max())] for c in features},
        "members": members,
        "ensemble": ensemble,
        "climatology": clim_model,
        "persistence": persistence,
        "baseline_thresholds": baseline_thresholds,
        "quantile_model": quantile,
        "calibration_methods": {m.name: m.calibrator.method for m in members},
        "thresholds": {**{m.name: m.threshold for m in members}, "ensemble": ensemble.threshold, **baseline_thresholds},
        "fit_seconds": timings,
        "seed": exp_cfg.seed,
        "base_rates": {k: float(v["target_event"].mean()) for k, v in split(df, data_cfg).items()},
        "data_manifest": (info or {}).get("imd_manifest", []),
        "era5_files": (info or {}).get("era5_files", []),
        "config": exp_cfg.model_dump(),
    }
    return bundle


def feature_importance(bundle: dict[str, Any], cal: pd.DataFrame, n_rows: int, seed: int) -> dict[str, Any]:
    """Permutation importance (Brier increase of the ensemble, calibration years) + XGBoost gain."""
    features = bundle["features"]
    sample = cal.sample(n=min(n_rows, len(cal)), random_state=seed)
    ensemble: Ensemble = bundle["ensemble"]

    X = sample[features].copy()
    y = sample["target_event"].to_numpy()
    base = brier(y, ensemble.predict_proba(X))
    rng = np.random.default_rng(seed)
    increase = {}
    for f in features:  # shuffle one column at a time; importance = mean Brier increase over 3 repeats
        original = X[f].to_numpy().copy()
        deltas = []
        for _ in range(3):
            X[f] = rng.permutation(original)
            deltas.append(brier(y, ensemble.predict_proba(X)) - base)
        X[f] = original
        increase[f] = float(np.mean(deltas))
    out: dict[str, Any] = {
        "permutation_brier_increase": dict(sorted(increase.items(), key=lambda kv: -kv[1])),
        "permutation_rows": len(sample),
        "baseline_brier": base,
    }
    for m in bundle["members"]:
        if hasattr(m.estimator, "get_booster"):
            gain = m.estimator.get_booster().get_score(importance_type="total_gain")
            total = sum(gain.values()) or 1.0
            out[f"{m.name}_gain_share"] = dict(sorted(
                {f: float(gain.get(f, 0.0)) / total for f in features}.items(), key=lambda kv: -kv[1]
            ))
    return out


# ----------------------------------------------------------------------------- evaluation


def predict_all(bundle: dict[str, Any], df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Calibrated + raw predictions of every forecast on df."""
    X = df[bundle["features"]]
    raw, calibrated = {}, {}
    for m in bundle["members"]:
        raw[m.name] = m.predict_raw(X)
        calibrated[m.name] = m.calibrator.transform(raw[m.name])
    member_probs = dict(calibrated)
    calibrated["ensemble"] = bundle["ensemble"].predict_proba(X, member_probs)
    calibrated["climatology"] = bundle["climatology"].predict_proba(df)
    calibrated["persistence"] = bundle["persistence"].predict_proba(df)
    spread = np.std(np.column_stack(list(member_probs.values())), axis=1)
    return {"calibrated": calibrated, "raw": raw, "spread": {"ensemble": spread}}


def evaluate(bundle: dict[str, Any], df: pd.DataFrame, data_cfg: DataConfig, exp_cfg: ExperimentConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score every forecast on the TEST years. Returns (results JSON, extras for figures/app)."""
    test = split(df, data_cfg)["test"].reset_index(drop=True)
    y = test["target_event"].to_numpy()
    preds = predict_all(bundle, test)
    p_clim = preds["calibrated"]["climatology"]
    ev = exp_cfg.evaluation
    boot = DateBlockBootstrap(test["date"].to_numpy(), ev.n_bootstrap, ev.block_days, exp_cfg.seed)

    order = ["climatology", "persistence", *[m.name for m in bundle["members"]], "ensemble"]
    thresholds = bundle["thresholds"]
    results: dict[str, Any] = {"calibrated": {}, "uncalibrated_members": {}}
    boot_samples: dict[str, dict[str, np.ndarray]] = {}
    for name in order:
        p = preds["calibrated"][name]
        scores = probability_scores(y, p, p_clim, thresholds[name], ev.n_reliability_bins)
        samples = boot.samples(y, p, p_clim, thresholds[name])
        for metric, s in samples.items():
            scores[f"{metric}_ci95"] = ci(s)
        boot_samples[name] = samples
        results["calibrated"][name] = scores
    for name, p in preds["raw"].items():  # reported separately and clearly labelled
        s = probability_scores(y, p, p_clim, 0.5, ev.n_reliability_bins)
        results["uncalibrated_members"][name] = {k: s[k] for k in ("brier", "bss_vs_climatology", "log_loss", "roc_auc", "pr_auc", "ece")}

    # Per-year scores of the ensemble and climatology
    per_year = {}
    for year, idx in test.groupby("year").indices.items():
        yy = y[idx]
        row = {"base_rate": float(yy.mean()), "n_events": int(yy.sum())}
        for name in ("ensemble", "climatology", "persistence"):
            s = probability_scores(yy, preds["calibrated"][name][idx], p_clim[idx], thresholds[name])
            row[name] = {k: s[k] for k in ("brier", "bss_vs_climatology", "pr_auc", "csi")}
        per_year[int(year)] = row
    results["per_year"] = per_year

    # BSS of the ensemble per grid cell (vs climatology)
    cell = test[["lat", "lon"]].copy()
    cell["se_ens"] = (preds["calibrated"]["ensemble"] - y) ** 2
    cell["se_clim"] = (p_clim - y) ** 2
    cell["events"] = y
    g = cell.groupby(["lat", "lon"]).agg(se_ens=("se_ens", "sum"), se_clim=("se_clim", "sum"), events=("events", "sum")).reset_index()
    g["bss"] = 1 - g["se_ens"] / g["se_clim"]
    results["cell_bss_summary"] = {
        "median": float(g["bss"].median()),
        "fraction_positive": float((g["bss"] > 0).mean()),
        "n_cells": len(g),
    }

    # Quantile regression: interval coverage on test
    if bundle.get("quantile_model") is not None:
        q = bundle["quantile_model"].predict(test[bundle["features"]])
        qs = bundle["quantile_model"].quantiles
        rain = test["target_rain"].to_numpy()
        inside = (rain >= q[:, 0]) & (rain <= q[:, -1])
        wet = rain >= 1.0
        results["quantile_regression"] = {
            "quantiles": qs,
            "nominal_coverage": qs[-1] - qs[0],
            "coverage_all_days": float(inside.mean()),
            "coverage_wet_days_ge1mm": float(inside[wet].mean()),
            "coverage_event_days": float(inside[y == 1].mean()) if y.sum() else np.nan,
            "mean_width_mm": float((q[:, -1] - q[:, 0]).mean()),
            "crossing_rows": int((np.diff(q, axis=1) < 0).sum()),
            "median_mae_mm": float(np.mean(np.abs(q[:, len(qs) // 2] - rain))),
        }

    # Sanity checks
    rng = np.random.default_rng(exp_cfg.seed)
    y_shuffled = rng.permutation(y)
    shuffled = probability_scores(y_shuffled, preds["calibrated"]["ensemble"], p_clim, thresholds["ensemble"])
    results["sanity"] = {
        "shuffled_target_ensemble": {k: shuffled[k] for k in ("bss_vs_climatology", "roc_auc", "pr_auc")},
        "shuffled_target_base_rate": float(y_shuffled.mean()),
        "max_feature_date_lt_target_date": bool((test["date"] < test["target_date"]).all()),
        "test_years_seen_by_calibration": sorted(set(bundle["splits"]["calibration"]) & set(bundle["splits"]["test"])),
    }
    results["test_rows"] = len(test)
    results["test_dates"] = int(test["date"].nunique())
    results["base_rates"] = bundle["base_rates"]
    results["thresholds"] = thresholds
    results["calibration_methods"] = bundle["calibration_methods"]
    results["label"] = bundle["label"]
    results["data_source"] = bundle["data_source"]
    results["experiment"] = bundle["experiment"]

    extras = {
        "test": test,
        "preds": preds,
        "cell_bss": g[["lat", "lon", "bss", "events"]],
        "boot_samples": boot_samples,
        "boot_dates": boot.unique_dates,
    }
    return results, extras
