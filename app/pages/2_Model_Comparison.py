"""Model Comparison: Experiment A vs B, baselines, per-year skill, skill map and feature importance."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    DIVERGING,
    EXPERIMENT_LABELS,
    MODEL_LABELS,
    SERIES,
    cell_bss,
    comparison,
    experiments,
    grid,
    importance,
    provenance_caption,
    require_serving,
    results,
)

st.set_page_config(page_title="Model Comparison · MonsoonCast", layout="wide")
require_serving()
st.title("Model Comparison")
provenance_caption()
exps = experiments()

metric = st.selectbox("Score", ["bss_vs_climatology", "pr_auc", "csi"], format_func={"bss_vs_climatology": "Brier skill score vs climatology", "pr_auc": "PR-AUC", "csi": "CSI"}.get)
fig = go.Figure()
for k, name in enumerate(exps):
    cal = results(name)["calibrated"]
    models = list(cal)
    vals = [cal[m][metric] for m in models]
    lo = [cal[m][metric] - cal[m][f"{metric}_ci95"][0] for m in models]
    hi = [cal[m][f"{metric}_ci95"][1] - cal[m][metric] for m in models]
    fig.add_trace(go.Scatter(x=vals, y=[MODEL_LABELS.get(m, m) for m in models], mode="markers", name=f"Experiment {name}",
                             marker={"size": 10, "color": SERIES[k]}, error_x={"type": "data", "array": hi, "arrayminus": lo, "thickness": 2}))
fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10}, yaxis={"autorange": "reversed"},
                  xaxis_title="Test 2020–2025 with 95% block-bootstrap CI", legend={"orientation": "h"})
st.plotly_chart(fig, width="stretch")

diff = comparison()
if diff:
    st.subheader("Does ERA5 help? Experiment B minus A")
    rows = [{"Forecast": MODEL_LABELS.get(m, m),
             **{f"Δ {lbl}": f"{d[k]['b_minus_a']:+.4f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]" + (" *" if d[k]["significant"] else "")
                for k, lbl in [("bss_vs_climatology", "BSS"), ("pr_auc", "PR-AUC"), ("csi", "CSI")]}}
            for m, d in diff.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Paired bootstrap on identical test cases. * = 95% CI excludes 0. "
               + EXPERIMENT_LABELS["B"] + ": ERA5 is not available in real time.")

st.subheader("Skill per test year (ensemble)")
years = sorted(results("A")["per_year"])
fig = go.Figure()
for k, name in enumerate(exps):
    py = results(name)["per_year"]
    fig.add_trace(go.Bar(x=years, y=[py[y]["ensemble"]["bss_vs_climatology"] for y in years], name=f"Experiment {name}", marker_color=SERIES[k]))
fig.update_layout(height=300, barmode="group", yaxis_title="BSS vs climatology", margin={"l": 10, "r": 10, "t": 10, "b": 10})
st.plotly_chart(fig, width="stretch")

st.subheader("Where is the model skilful? Ensemble BSS per grid cell")
cols = st.columns(len(exps))
for col, name in zip(cols, exps):
    g = grid(cell_bss(name), "bss")
    lim = float(cell_bss(name)["bss"].abs().quantile(0.98))
    f = go.Figure(go.Heatmap(z=g.values, x=g.columns, y=g.index, colorscale=DIVERGING, zmin=-lim, zmax=lim, colorbar={"title": "BSS"}))
    f.update_layout(title=f"Experiment {name}", height=380, yaxis={"scaleanchor": "x"}, margin={"l": 10, "r": 10, "t": 40, "b": 10})
    col.plotly_chart(f, width="stretch")
st.caption("Blue = better than climatology, red = worse. Computed over all test-period days of each cell.")

st.subheader("Feature importance")
name = st.radio("Experiment", exps, horizontal=True)
imp = importance(name)
perm = pd.Series(imp["permutation_brier_increase"]).sort_values()
f = go.Figure(go.Bar(x=perm.values * 1e4, y=perm.index, orientation="h", marker_color=SERIES[0]))
f.update_layout(height=max(320, 22 * len(perm)), xaxis_title="Brier increase when the feature is shuffled (×10⁻⁴), calibration years",
                margin={"l": 10, "r": 10, "t": 10, "b": 10})
st.plotly_chart(f, width="stretch")
if "xgboost_gain_share" in imp:
    st.caption("XGBoost total-gain share (top 5): " + ", ".join(f"{k} {v:.1%}" for k, v in list(imp["xgboost_gain_share"].items())[:5]))
