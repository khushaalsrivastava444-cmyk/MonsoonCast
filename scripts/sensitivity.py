"""Robustness checks (Phase 5), all on real data with the same pipeline as the main experiments.

1. Rolling origin: for each test year Y in 2018-2025 train on 2001..Y-4, calibrate on Y-3..Y-1, test on Y.
2. Event definition: >= 64.5 mm (IMD heavy), >= 115.6 mm (IMD very heavy), per-cell 95th percentile (train years).
3. Lead time: 2 and 3 days.

    python scripts/sensitivity.py --experiments A B --parts rolling thresholds lead

Writes reports/sensitivity.json, reports/sensitivity.md and reports/figures/rolling_origin.png.
Bootstrap resamples are reduced (200) to keep the runtime reasonable; the main results use 500.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from monsooncast.config import (  # noqa: E402
    DataConfig,
    ExperimentConfig,
    load_data_config,
    load_experiment_config,
    project_path,
)
from monsooncast.data.era5 import load_era5  # noqa: E402
from monsooncast.data.imd import load_imd  # noqa: E402
from monsooncast.pipeline import evaluate, prepare_features, train  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sensitivity")
log.setLevel(logging.INFO)

SERIES = ["#257de0", "#f47230", "#00b894"]
KEEP = ("brier", "bss_vs_climatology", "bss_vs_climatology_ci95", "pr_auc", "pr_auc_ci95", "roc_auc", "csi", "csi_ci95", "ece")


def run_variant(data_cfg: DataConfig, exp_cfg: ExperimentConfig, rain, manifest, era5) -> dict:
    t0 = time.time()
    df, clim, info = prepare_features(data_cfg, exp_cfg, rain=rain, manifest=manifest, era5=era5)
    bundle = train(df, clim, data_cfg, exp_cfg, info)
    results, _ = evaluate(bundle, df, data_cfg, exp_cfg)
    out = {
        "test_years": bundle["splits"]["test"],
        "base_rate_test": results["base_rates"]["test"],
        "n_test_events": int(sum(v["n_events"] for v in results["per_year"].values())),
        "seconds": round(time.time() - t0),
    }
    for name in ("ensemble", "climatology", "persistence"):
        out[name] = {k: results["calibrated"][name][k] for k in KEEP}
    return out


def from_main_run(exp: ExperimentConfig) -> dict:
    """The default setting (>= 50 mm, lead 1) is the main experiment: reuse its results (500 resamples)."""
    r = json.loads((load_experiment_config(experiment=exp.name).run_dir / "results.json").read_text())
    out = {"test_years": list(range(2020, 2026)), "base_rate_test": r["base_rates"]["test"],
           "n_test_events": int(sum(v["n_events"] for v in r["per_year"].values())), "seconds": 0, "from_main_run": True}
    for name in ("ensemble", "climatology", "persistence"):
        out[name] = {k: r["calibrated"][name][k] for k in KEEP}
    return out


def with_target(data_cfg: DataConfig, **target) -> DataConfig:
    return data_cfg.model_copy(update={"target": data_cfg.target.model_copy(update=target)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", nargs="+", default=["A", "B"])
    parser.add_argument("--parts", nargs="+", default=["rolling", "thresholds", "lead"])
    parser.add_argument("--n-bootstrap", type=int, default=200)
    args = parser.parse_args()

    base = load_data_config()
    rain, manifest = load_imd(base, base.all_years)
    era5 = None
    out_path = project_path("reports/sensitivity.json")
    report = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for exp_name in args.experiments:
        exp = load_experiment_config(experiment=exp_name)
        exp = exp.model_copy(update={
            "evaluation": exp.evaluation.model_copy(update={"n_bootstrap": args.n_bootstrap}),
            "quantile_regression": exp.quantile_regression.model_copy(update={"enabled": False}),
        })
        if exp.features.use_era5 and era5 is None:
            era5 = load_era5(base.resolve_era5_dir(), base.all_years, base.era5.filename_template)
        rep = report.setdefault(exp_name, {})

        if "rolling" in args.parts:
            rep["rolling_origin"] = {}
            for year in range(2018, 2026):
                cfg = base.model_copy(update={"splits": base.splits.model_copy(update={
                    "train": [2001, year - 4], "calibration": [year - 3, year - 1], "test": [year, year]})})
                rep["rolling_origin"][str(year)] = r = run_variant(cfg, exp, rain, manifest, era5)
                log.info(f"{exp_name} rolling {year}: BSS {r['ensemble']['bss_vs_climatology']:.3f} ({r['seconds']}s)")
                out_path.write_text(json.dumps(report, indent=2))

        if "thresholds" in args.parts:
            rep["thresholds"] = {}
            rep["thresholds"]["ge_50mm"] = from_main_run(exp)
            for label, target in [("ge_64.5mm", {"threshold_mm": 64.5}),
                                  ("ge_115.6mm", {"threshold_mm": 115.6}), ("per_cell_p95", {"percentile": 95.0})]:
                rep["thresholds"][label] = r = run_variant(with_target(base, **target), exp, rain, manifest, era5)
                log.info(f"{exp_name} threshold {label}: base rate {r['base_rate_test']:.4f}, BSS {r['ensemble']['bss_vs_climatology']:.3f}")
                out_path.write_text(json.dumps(report, indent=2))

        if "lead" in args.parts:
            rep["lead_days"] = {}
            rep["lead_days"]["1"] = from_main_run(exp)
            for lead in (2, 3):
                rep["lead_days"][str(lead)] = r = run_variant(with_target(base, lead_days=lead), exp, rain, manifest, era5)
                log.info(f"{exp_name} lead {lead}: BSS {r['ensemble']['bss_vs_climatology']:.3f}")
                out_path.write_text(json.dumps(report, indent=2))

    write_markdown(report)


def write_markdown(report: dict) -> None:
    def cell(d, k):
        return f"{d[k]:.3f} [{d[k + '_ci95'][0]:.3f}, {d[k + '_ci95'][1]:.3f}]"

    md = ["# Sensitivity and robustness (real data)", "",
          "Ensemble = mean of calibrated members; BSS is relative to the smoothed climatology of the same event definition.",
          "95% CIs: spatial-date block bootstrap, 200 resamples (500 for the main-run rows: >= 50 mm, lead 1).", ""]
    for exp_name, rep in report.items():
        if "rolling_origin" in rep:
            md += [f"## Experiment {exp_name}: rolling-origin evaluation", "",
                   "Train 2001..Y−4, calibrate Y−3..Y−1, test Y.", "",
                   "| Test year | Base rate | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Climatology PR-AUC | CSI |", "|---|---|---|---|---|---|"]
            for y, r in rep["rolling_origin"].items():
                md.append(f"| {y} | {r['base_rate_test']:.4f} | {cell(r['ensemble'], 'bss_vs_climatology')} | {cell(r['ensemble'], 'pr_auc')} | {r['climatology']['pr_auc']:.3f} | {r['ensemble']['csi']:.3f} |")
            bss = [r["ensemble"]["bss_vs_climatology"] for r in rep["rolling_origin"].values()]
            md += ["", f"Ensemble BSS across the {len(bss)} origins run: mean {np.mean(bss):.3f}, min {np.min(bss):.3f}, max {np.max(bss):.3f}; positive in {sum(b > 0 for b in bss)}/{len(bss)} years.", ""]
        if "thresholds" in rep:
            md += [f"## Experiment {exp_name}: event definition (test 2020–2025)", "",
                   "| Event | Test base rate | Test events | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Climatology PR-AUC | CSI |", "|---|---|---|---|---|---|---|"]
            for label, r in rep["thresholds"].items():
                md.append(f"| {label} | {r['base_rate_test']:.4f} | {r['n_test_events']:,} | {cell(r['ensemble'], 'bss_vs_climatology')} | {cell(r['ensemble'], 'pr_auc')} | {r['climatology']['pr_auc']:.3f} | {r['ensemble']['csi']:.3f} |")
            md.append("")
        if "lead_days" in rep:
            md += [f"## Experiment {exp_name}: lead time (≥ 50 mm, test 2020–2025)", "",
                   "| Lead (days) | Ensemble BSS [95% CI] | Ensemble PR-AUC [95% CI] | Persistence BSS | CSI |", "|---|---|---|---|---|"]
            for lead, r in rep["lead_days"].items():
                md.append(f"| {lead} | {cell(r['ensemble'], 'bss_vs_climatology')} | {cell(r['ensemble'], 'pr_auc')} | {r['persistence']['bss_vs_climatology']:.3f} | {r['ensemble']['csi']:.3f} |")
            md.append("")
    missing = []
    for exp_name in ("A", "B"):
        rep = report.get(exp_name, {})
        done = set(rep.get("rolling_origin", {}))
        missing += [f"{exp_name} rolling origin {y}" for y in range(2018, 2026) if str(y) not in done]
        missing += [f"{exp_name} {part}" for part in ("thresholds", "lead_days") if part not in rep]
    md += ["## Runs not completed", "", *(f"- {m}: not run (time limit)" for m in missing)] if missing else []
    project_path("reports/sensitivity.md").write_text("\n".join(md), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for k, (exp_name, rep) in enumerate(report.items()):
        if "rolling_origin" not in rep:
            continue
        years = [int(y) for y in rep["rolling_origin"]]
        vals = np.array([r["ensemble"]["bss_vs_climatology"] for r in rep["rolling_origin"].values()])
        lo = np.array([r["ensemble"]["bss_vs_climatology_ci95"][0] for r in rep["rolling_origin"].values()])
        hi = np.array([r["ensemble"]["bss_vs_climatology_ci95"][1] for r in rep["rolling_origin"].values()])
        off = (k - 0.5) * 0.18 if len(report) > 1 else 0
        ax.errorbar(np.array(years) + off, vals, yerr=[vals - lo, hi - vals], fmt="o-", ms=5, lw=2, color=SERIES[k], label=f"Exp. {exp_name}")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_ylabel("Ensemble BSS vs climatology")
    ax.set_title("Rolling-origin evaluation: one test year at a time (95% CI)", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
    ax.legend(frameon=False)
    fig.savefig(project_path("reports/figures/rolling_origin.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
