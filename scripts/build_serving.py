"""Build the small files the deployed API and Streamlit app need (committed to git).

Only forecasts, model parameters and verification scores are written -- never observed IMD rainfall
values, which are not redistributed (see DECISIONS.md).

    python scripts/build_serving.py

artifacts/serving/
    model_bundle.joblib      Experiment A members + calibrators + thresholds + medians + provenance (API)
    test_predictions.parquet test-period (2020-2025) forecast probabilities per cell and day:
                             climatology baseline, A and B ensemble and member spread (app)
    results_<X>.json, feature_importance_<X>.json, cell_bss_<X>.csv   (app)
    spread_error_<X>.json    member spread vs ensemble error by spread decile (app)
    comparison.json          B - A differences (app)
    provenance.json          per experiment: data source, splits, target, training date, input files (app)
"""

from __future__ import annotations

import json
import shutil

import joblib
import numpy as np
import pandas as pd

from monsooncast.config import load_experiment_config, project_path

SERVE_KEYS = [
    "experiment", "description", "created", "data_source", "label", "target", "domain", "splits", "features",
    "feature_medians", "feature_ranges", "members", "ensemble", "quantile_model", "calibration_methods",
    "thresholds", "seed", "base_rates", "data_manifest", "era5_files",
]


def spread_error(preds: pd.DataFrame, threshold_mm: float) -> list[dict]:
    """Mean member spread and mean |probability - outcome| in each spread decile (scores only)."""
    y = (preds["target_rain"].to_numpy() >= threshold_mm).astype(float)
    bins = pd.qcut(preds["spread"].to_numpy(), 10, duplicates="drop")
    tab = pd.DataFrame({"spread": preds["spread"].to_numpy(), "abs_err": np.abs(preds["p_ensemble"].to_numpy() - y)})
    tab = tab.groupby(bins, observed=True).agg(spread=("spread", "mean"), abs_err=("abs_err", "mean"), n=("spread", "size"))
    return [{"spread": round(float(r.spread), 5), "abs_err": round(float(r.abs_err), 5), "n": int(r.n)} for r in tab.itertuples()]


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

    provenance = {}
    merged = None
    for name, run in runs.items():
        b = full if name == "A" else joblib.load(run / "model_bundle.joblib")
        provenance[name] = {k: b[k] for k in ("experiment", "label", "description", "data_source", "created", "splits", "target", "domain")}
        provenance[name]["imd_files"] = len(b["data_manifest"])
        provenance[name]["era5_files"] = len(b.get("era5_files") or [])
        for f, target in [("results.json", f"results_{name}.json"), ("feature_importance.json", f"feature_importance_{name}.json"), ("cell_bss.csv", f"cell_bss_{name}.csv")]:
            shutil.copy(run / f, out / target)
        preds = pd.read_parquet(run / "test_predictions.parquet")
        keep = preds[["date", "lat", "lon", "p_ensemble", "spread"]].rename(columns={"p_ensemble": f"p_{name}", "spread": f"spread_{name}"})
        (out / f"spread_error_{name}.json").write_text(json.dumps(spread_error(preds, full["target"]["threshold_mm"]), indent=2))
        if merged is None:
            merged = preds[["date", "lat", "lon", "p_climatology"]].merge(keep, on=["date", "lat", "lon"])
        else:
            merged = merged.merge(keep, on=["date", "lat", "lon"])
    # Forecast columns only (no observed rainfall). Rounded to 1e-4: much better compression.
    for c in merged.columns:
        if c.startswith(("p_", "spread_")):
            merged[c] = merged[c].round(4).astype("float32")
    merged.to_parquet(out / "test_predictions.parquet", index=False, compression="zstd")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str))
    comparison = project_path("reports/results.json")
    if comparison.is_file():
        data = json.loads(comparison.read_text())
        (out / "comparison.json").write_text(json.dumps(data.get("b_minus_a", {}), indent=2))

    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(project_path('.'))}")


if __name__ == "__main__":
    main()
