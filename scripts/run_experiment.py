"""Run one experiment end-to-end on REAL data: features -> train -> calibrate -> evaluate on test.

    python scripts/run_experiment.py --experiment A     # IMD antecedent rainfall only
    python scripts/run_experiment.py --experiment B     # + ERA5 (needs scripts/download_era5.py first)

Outputs (artifacts/experiment_<X>/):
    model_bundle.joblib      models, calibrators, thresholds, features, medians, provenance, data manifest
    results.json             test-year scores with 95% bootstrap CIs, per-year scores, sanity checks
    feature_importance.json  permutation importance (calibration years) + XGBoost gain
    bootstrap_samples.npz    bootstrap distributions (used for B - A differences)
    test_predictions.parquet slim test-period predictions (used by the app and figures)
    cell_bss.csv             ensemble BSS vs climatology per grid cell
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

from monsooncast.config import load_data_config, load_experiment_config
from monsooncast.pipeline import evaluate, feature_importance, prepare_features, split, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_experiment")


def to_json(obj):
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="A")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--dataset-root", default=None)
    args = parser.parse_args()

    data_cfg = load_data_config(args.data_config)
    exp_cfg = load_experiment_config(args.experiment_config, args.experiment)
    out = exp_cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    df, clim, info = prepare_features(data_cfg, exp_cfg, args.dataset_root)
    logger.info(f"Features ready ({info['feature_build_seconds']}s for the feature table).")

    bundle = train(df, clim, data_cfg, exp_cfg, info)
    bundle["coverage"] = info["coverage"]
    joblib.dump(bundle, out / "model_bundle.joblib", compress=3)

    importance = feature_importance(bundle, split(df, data_cfg)["calibration"], exp_cfg.evaluation.permutation_rows, exp_cfg.seed)
    (out / "feature_importance.json").write_text(json.dumps(to_json(importance), indent=2))

    results, extras = evaluate(bundle, df, data_cfg, exp_cfg)
    results["runtime_seconds"] = {"feature_table": info["feature_build_seconds"], "fit": bundle["fit_seconds"], "total": round(time.time() - t_start, 1)}
    results["coverage"] = info["coverage"]
    (out / "results.json").write_text(json.dumps(to_json(results), indent=2))

    np.savez_compressed(
        out / "bootstrap_samples.npz",
        dates=extras["boot_dates"].astype("datetime64[D]").astype(str),
        **{f"{model}__{metric}": s for model, d in extras["boot_samples"].items() for metric, s in d.items()},
    )
    test, preds = extras["test"], extras["preds"]
    slim = pd.DataFrame({
        "date": test["date"].values.astype("datetime64[D]"),
        "lat": test["lat"].values,
        "lon": test["lon"].values,
        "rain_d0": test["rain_d0"].values,
        "target_rain": test["target_rain"].values,
        "p_ensemble": preds["calibrated"]["ensemble"].astype(np.float32),
        "p_climatology": preds["calibrated"]["climatology"].astype(np.float32),
        "spread": preds["spread"]["ensemble"].astype(np.float32),
    })
    if bundle.get("quantile_model") is not None:
        q = bundle["quantile_model"].predict(test[bundle["features"]]).astype(np.float32)
        slim["q10"], slim["q50"], slim["q90"] = q[:, 0], q[:, 1], q[:, -1]
    slim.to_parquet(out / "test_predictions.parquet", index=False)
    extras["cell_bss"].to_csv(out / "cell_bss.csv", index=False)

    ens = results["calibrated"]["ensemble"]
    logger.info(
        f"Experiment {exp_cfg.name} done in {time.time() - t_start:.0f}s. Ensemble test: "
        f"BSS={ens['bss_vs_climatology']:.3f} {np.round(ens['bss_vs_climatology_ci95'], 3).tolist()}, "
        f"PR-AUC={ens['pr_auc']:.3f}, CSI={ens['csi']:.3f}"
    )


if __name__ == "__main__":
    main()
