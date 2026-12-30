"""SHAP summary for the XGBoost member, using XGBoost's built-in TreeSHAP (no extra dependency).

    python scripts/explain.py --experiment A

SHAP values explain the raw (log-odds) XGBoost output on a random sample of TEST cell-days.
Writes reports/figures/shap_summary_<X>.png and reports/shap_<X>.json.
"""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from monsooncast.config import load_data_config, load_experiment_config, project_path  # noqa: E402
from monsooncast.pipeline import prepare_features, split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="A")
    parser.add_argument("--rows", type=int, default=20000)
    args = parser.parse_args()

    data_cfg = load_data_config()
    exp_cfg = load_experiment_config(experiment=args.experiment)
    bundle = joblib.load(exp_cfg.run_dir / "model_bundle.joblib")
    member = next(m for m in bundle["members"] if m.name == "xgboost")
    df, _, _ = prepare_features(data_cfg, exp_cfg)
    test = split(df, data_cfg)["test"].sample(n=args.rows, random_state=exp_cfg.seed)
    X = test[bundle["features"]]

    contrib = member.estimator.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]  # drop bias column
    mean_abs = np.abs(contrib).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:12]
    names = [bundle["features"][i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    rng = np.random.default_rng(0)
    for row, i in enumerate(order[::-1]):
        vals = X.iloc[:, i].to_numpy()
        rank = vals.argsort().argsort() / max(len(vals) - 1, 1)  # colour = feature value percentile
        ax.scatter(contrib[:, i], row + rng.uniform(-0.3, 0.3, len(vals)), c=rank, cmap="Blues", vmin=-0.2, vmax=1,
                   s=4, alpha=0.6, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)), names[::-1])
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("SHAP value (change in log-odds of ≥ 50 mm next day)")
    ax.set_title(f"XGBoost SHAP summary, {args.rows:,} test cell-days — Exp. {args.experiment}\n"
                 "dark = high feature value, light = low", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    figs = project_path("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / f"shap_summary_{args.experiment}.png", dpi=150, bbox_inches="tight")
    out = {bundle["features"][i]: float(mean_abs[i]) for i in np.argsort(mean_abs)[::-1]}
    project_path(f"reports/shap_{args.experiment}.json").write_text(json.dumps({"mean_abs_shap_logodds": out, "rows": args.rows}, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
