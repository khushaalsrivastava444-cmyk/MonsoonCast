"""Build the small files the deployed API and Streamlit app need (committed to git, no raw data).

    python scripts/build_serving.py

artifacts/serving/
    model_bundle.joblib      Experiment A members + calibrators + thresholds + medians + provenance (API)
    test_predictions.parquet test-period (2020-2025) predictions per cell and day, A and B (app)
    results_<X>.json, feature_importance_<X>.json, cell_bss_<X>.csv   (app)
    comparison.json          B - A differences (app)
"""

from __future__ import annotations

import json
import shutil

import joblib
import pandas as pd

from monsooncast.config import load_experiment_config, project_path

SERVE_KEYS = [
    "experiment", "description", "created", "data_source", "label", "target", "domain", "splits", "features",
    "feature_medians", "feature_ranges", "members", "ensemble", "quantile_model", "calibration_methods",
    "thresholds", "seed", "base_rates", "data_manifest", "era5_files",
]


def main() -> None:
    out = project_path("artifacts/serving")
    out.mkdir(parents=True, exist_ok=True)
    runs = {n: load_experiment_config(experiment=n).run_dir for n in ("A", "B")}
    runs = {n: d for n, d in runs.items() if (d / "results.json").is_file()}
    if "A" not in runs:
        raise SystemExit("Experiment A results missing; run scripts/run_experiment.py --experiment A first.")

    full = joblib.load(runs["A"] / "model_bundle.joblib")
    slim = {k: full[k] for k in SERVE_KEYS if k in full}
    results_a = json.loads((runs["A"] / "results.json").read_text())
    ens = results_a["calibrated"]["ensemble"]
    slim["test_summary"] = {k: ens[k] for k in ("brier", "bss_vs_climatology", "bss_vs_climatology_ci95", "pr_auc", "roc_auc", "csi", "pod", "far", "ece")}
    joblib.dump(slim, out / "model_bundle.joblib", compress=("xz", 6))

    merged = None
    for name, run in runs.items():
        for f, target in [("results.json", f"results_{name}.json"), ("feature_importance.json", f"feature_importance_{name}.json"), ("cell_bss.csv", f"cell_bss_{name}.csv")]:
            shutil.copy(run / f, out / target)
        preds = pd.read_parquet(run / "test_predictions.parquet")
        keep = preds[["date", "lat", "lon", "p_ensemble", "spread"]].rename(columns={"p_ensemble": f"p_{name}", "spread": f"spread_{name}"})
        if merged is None:
            merged = preds[["date", "lat", "lon", "rain_d0", "target_rain", "p_climatology", "q10", "q50", "q90"]].merge(keep, on=["date", "lat", "lon"])
        else:
            merged = merged.merge(keep, on=["date", "lat", "lon"])
    # Round to the precision the app shows (0.1 mm, 1e-4 probability): much better compression.
    for c in merged.columns:
        if c.startswith(("p_", "spread_")):
            merged[c] = merged[c].round(4).astype("float32")
        elif c not in ("date", "lat", "lon"):
            merged[c] = merged[c].round(1).astype("float32")
    merged.to_parquet(out / "test_predictions.parquet", index=False, compression="zstd")
    comparison = project_path("reports/results.json")
    if comparison.is_file():
        data = json.loads(comparison.read_text())
        (out / "comparison.json").write_text(json.dumps(data.get("b_minus_a", {}), indent=2))

    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(project_path('.'))}")


if __name__ == "__main__":
    main()
