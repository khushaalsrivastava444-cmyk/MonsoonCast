"""Build the comparison table (markdown + JSON), B - A differences and figures from saved results.

    python scripts/make_report.py            # uses artifacts/experiment_A and (if present) experiment_B

Outputs: reports/results.md, reports/results.json, reports/figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from monsooncast.config import load_experiment_config, project_path  # noqa: E402
from monsooncast.metrics import ci  # noqa: E402

# Reference palette (validated categorical order; diverging blue <-> red with gray midpoint).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#efefef", "#257de0"])
MODEL_LABELS = {
    "climatology": "Climatology (smoothed)",
    "persistence": "Persistence",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Hist. gradient boosting",
    "xgboost": "XGBoost",
    "ensemble": "Ensemble (mean of calibrated)",
}
METRICS = ["bss_vs_climatology", "pr_auc", "csi"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(name: str) -> dict | None:
    run = load_experiment_config(experiment=name).run_dir
    if not (run / "results.json").is_file():
        return None
    return {
        "dir": run,
        "results": json.loads((run / "results.json").read_text()),
        "importance": json.loads((run / "feature_importance.json").read_text()),
        "boot": np.load(run / "bootstrap_samples.npz"),
        "cells": pd.read_csv(run / "cell_bss.csv"),
    }


def fmt(v, ci_=None, digits=3):
    if v is None:
        return "–"
    s = f"{v:.{digits}f}"
    return s + (f" [{ci_[0]:.{digits}f}, {ci_[1]:.{digits}f}]" if ci_ else "")


def table(exp: dict, name: str) -> list[str]:
    r = exp["results"]
    lines = [
        f"### Experiment {name} — {r['label']}",
        "",
        "| Forecast | Brier | BSS vs clim. [95% CI] | Log-loss | ROC-AUC | PR-AUC [95% CI] | ECE | Thr. | POD | FAR | CSI [95% CI] | ETS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, s in r["calibrated"].items():
        lines.append(
            f"| {MODEL_LABELS.get(model, model)} | {fmt(s['brier'], digits=4)} | {fmt(s['bss_vs_climatology'], s['bss_vs_climatology_ci95'])} "
            f"| {fmt(s['log_loss'])} | {fmt(s['roc_auc'])} | {fmt(s['pr_auc'], s['pr_auc_ci95'])} | {fmt(s['ece'], digits=4)} "
            f"| {fmt(s['threshold'])} | {fmt(s['pod'])} | {fmt(s['far'])} | {fmt(s['csi'], s['csi_ci95'])} | {fmt(s['ets'])} |"
        )
    lines += ["", "Uncalibrated raw member outputs (for reference only — not comparable as probabilities):", "",
              "| Member (UNCALIBRATED) | Brier | BSS vs clim. | ROC-AUC | PR-AUC | ECE |", "|---|---|---|---|---|---|"]
    for model, s in r["uncalibrated_members"].items():
        lines.append(f"| {MODEL_LABELS.get(model, model)} | {fmt(s['brier'], digits=4)} | {fmt(s['bss_vs_climatology'])} | {fmt(s['roc_auc'])} | {fmt(s['pr_auc'])} | {fmt(s['ece'], digits=4)} |")
    return lines


def differences(a: dict, b: dict) -> dict:
    if not np.array_equal(a["boot"]["dates"], b["boot"]["dates"]):
        raise ValueError("Experiments A and B were not evaluated on the same test dates.")
    out = {}
    for model in a["results"]["calibrated"]:
        out[model] = {}
        for m in METRICS:
            diff = b["boot"][f"{model}__{m}"] - a["boot"][f"{model}__{m}"]  # same resamples (same seed and dates)
            point = b["results"]["calibrated"][model][m] - a["results"]["calibrated"][model][m]
            lo, hi = ci(diff)
            out[model][m] = {"b_minus_a": point, "ci95": [lo, hi], "significant": bool(lo > 0 or hi < 0)}
    return out


# ----------------------------------------------------------------------------- figures


def fig_skill(exps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    models = list(next(iter(exps.values()))["results"]["calibrated"])
    y = np.arange(len(models))
    for ax, metric, title in zip(axes, METRICS, ["Brier skill score vs climatology", "PR-AUC", "CSI at calibrated threshold"]):
        for k, (name, e) in enumerate(exps.items()):
            cal = e["results"]["calibrated"]
            vals = np.array([cal[m][metric] for m in models])
            lo = np.array([cal[m][f"{metric}_ci95"][0] for m in models])
            hi = np.array([cal[m][f"{metric}_ci95"][1] for m in models])
            off = (k - (len(exps) - 1) / 2) * 0.28
            ax.errorbar(vals, y + off, xerr=[vals - lo, hi - vals], fmt="o", ms=5, lw=2, color=SERIES[k],
                        label=f"Exp. {name}", capsize=0)
        if metric == "bss_vs_climatology":
            ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [MODEL_LABELS.get(m, m) for m in models])
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="lower right")
    fig.suptitle("Test years 2020–2025: scores with 95% spatial-date block-bootstrap CIs", x=0.01, ha="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def fig_reliability(exps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(exps), figsize=(4.2 * len(exps), 4), squeeze=False)
    for ax, (name, e) in zip(axes[0], exps.items()):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
        cal = e["results"]["calibrated"]
        for k, model in enumerate([m for m in cal if m != "persistence"]):
            rel = cal[model]["reliability"]
            pts = [(p, o) for p, o, c in zip(rel["mean_predicted"], rel["observed_frequency"], rel["count"]) if c >= 200 and p is not None]
            if pts:
                px, py = zip(*pts)
                ax.plot(px, py, marker="o", ms=4, lw=2, color=SERIES[k], label=f"{MODEL_LABELS.get(model, model)} (ECE {cal[model]['ece']:.4f})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast probability", ylabel="Observed frequency")
        ax.set_title(f"Reliability, test years — Experiment {name}", loc="left", fontsize=9, color=INK)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def fig_maps(exps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(exps), figsize=(5 * len(exps), 3.8), squeeze=False)
    lim = max(np.nanpercentile(np.abs(e["cells"]["bss"]), 98) for e in exps.values())
    for ax, (name, e) in zip(axes[0], exps.items()):
        grid = e["cells"].pivot(index="lat", columns="lon", values="bss")
        im = ax.pcolormesh(grid.columns, grid.index, grid.values, cmap=DIVERGING, vmin=-lim, vmax=lim, shading="nearest")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        ax.set_title(f"Ensemble BSS vs climatology per cell — Exp. {name}", loc="left", fontsize=9, color=INK)
        fig.colorbar(im, ax=ax, shrink=0.8, label="BSS (blue = skill, red = worse than climatology)")
    fig.savefig(path)
    plt.close(fig)


def fig_per_year(exps: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    years = sorted(next(iter(exps.values()))["results"]["per_year"])
    x = np.arange(len(years))
    width = 0.8 / len(exps)
    for k, (name, e) in enumerate(exps.items()):
        vals = [e["results"]["per_year"][y]["ensemble"]["bss_vs_climatology"] for y in years]
        ax.bar(x + (k - (len(exps) - 1) / 2) * width, vals, width * 0.92, color=SERIES[k], label=f"Exp. {name}")
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(x, years)
    ax.set_ylabel("Ensemble BSS vs climatology")
    ax.set_title("Skill per test year", loc="left", fontsize=9, color=INK)
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_importance(exps: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(exps), figsize=(4.6 * len(exps), 4.2), squeeze=False)
    for ax, (name, e) in zip(axes[0], exps.items()):
        imp = pd.Series(e["importance"]["permutation_brier_increase"]).sort_values().tail(12)
        ax.barh(imp.index, imp.values * 1e4, color=SERIES[0], height=0.7)
        ax.set_xlabel("Brier increase when shuffled (×10⁻⁴)")
        ax.set_title(f"Permutation importance (calibration years) — Exp. {name}", loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    exps = {n: e for n in ("A", "B") if (e := load(n)) is not None}
    if not exps:
        raise SystemExit("No results found. Run scripts/run_experiment.py first.")
    reports = project_path("reports")
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    first = next(iter(exps.values()))["results"]
    md = [
        "# MonsoonCast — real-data results",
        "",
        "Generated by `scripts/make_report.py` from `artifacts/experiment_*/results.json`. Every number is from",
        "**IMD observed 0.25° daily gridded rainfall** (and, for Experiment B, ERA5 reanalysis): real observations only.",
        "",
        f"- Target: next-day rainfall ≥ {50} mm in a 0.25° cell, Central India 18–25°N, 73–82°E (1,073 cells), JJAS.",
        "- Splits: train 2001–2016 · calibration 2017–2019 (calibrators, thresholds) · test 2020–2025 (used once).",
        "- Event base rate: " + ", ".join(f"{k} {v:.4f}" for k, v in first["base_rates"].items()) + ".",
        f"- Test set: {first['test_rows']:,} cell-days on {first['test_dates']} issue days.",
        f"- 95% CIs: spatial-date block bootstrap ({len(next(iter(exps.values()))['boot']['ensemble__csi'])} resamples, 5-day blocks, all cells of a day together).",
        "",
    ]
    payload: dict = {"experiments": {n: e["results"] for n, e in exps.items()}}
    for name, e in exps.items():
        md += table(e, name) + [""]
    if {"A", "B"} <= set(exps):
        diff = differences(exps["A"], exps["B"])
        payload["b_minus_a"] = diff
        md += ["### Experiment B minus A (same test cases, paired bootstrap)", "",
               "| Forecast | ΔBSS [95% CI] | ΔPR-AUC [95% CI] | ΔCSI [95% CI] |", "|---|---|---|---|"]
        for model, d in diff.items():
            cells = [fmt(d[m]["b_minus_a"], d[m]["ci95"]) + (" *" if d[m]["significant"] else "") for m in METRICS]
            md.append(f"| {MODEL_LABELS.get(model, model)} | " + " | ".join(cells) + " |")
        md += ["", "\\* 95% CI excludes 0. Experiment B is a **retrospective reanalysis diagnostic**: ERA5 is not available in real time.", ""]

    md += ["### Per-year ensemble skill (test years)", "", "| Year | Base rate | " + " | ".join(f"BSS {n}" for n in exps) + " | " + " | ".join(f"PR-AUC {n}" for n in exps) + " |",
           "|---|---|" + "---|" * (2 * len(exps))]
    for y in sorted(first["per_year"]):
        row = first["per_year"][y]
        md.append(f"| {y} | {row['base_rate']:.4f} | " + " | ".join(fmt(e["results"]["per_year"][y]["ensemble"]["bss_vs_climatology"]) for e in exps.values())
                  + " | " + " | ".join(fmt(e["results"]["per_year"][y]["ensemble"]["pr_auc"]) for e in exps.values()) + " |")
    md += ["", "### Uncertainty and sanity checks", ""]
    for name, e in exps.items():
        r = e["results"]
        q = r.get("quantile_regression", {})
        s = r["sanity"]
        md.append(
            f"- **{name}**: 10–90% rain interval coverage {q.get('coverage_all_days', float('nan')):.3f} all days, "
            f"{q.get('coverage_wet_days_ge1mm', float('nan')):.3f} wet days, {q.get('coverage_event_days', float('nan')):.3f} event days "
            f"(nominal 0.80; crossings {q.get('crossing_rows')}). Shuffled-target ensemble: BSS {s['shuffled_target_ensemble']['bss_vs_climatology']:.3f}, "
            f"ROC-AUC {s['shuffled_target_ensemble']['roc_auc']:.3f}. Cells with positive BSS: {r['cell_bss_summary']['fraction_positive']:.0%}."
        )
    md += ["", "Figures: `reports/figures/skill_scores.png`, `reliability.png`, `bss_map.png`, `per_year_bss.png`, `feature_importance.png`.", ""]

    fig_skill(exps, figs / "skill_scores.png")
    fig_reliability(exps, figs / "reliability.png")
    fig_maps(exps, figs / "bss_map.png")
    fig_per_year(exps, figs / "per_year_bss.png")
    fig_importance(exps, figs / "feature_importance.png")
    (reports / "results.md").write_text("\n".join(md), encoding="utf-8")
    (reports / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {reports / 'results.md'}, {reports / 'results.json'} and figures in {figs}")


if __name__ == "__main__":
    main()
