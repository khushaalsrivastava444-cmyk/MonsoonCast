"""Uncertainty Analysis: reliability of the probabilities, member spread and rainfall intervals."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    MODEL_LABELS,
    SERIES,
    experiments,
    provenance_caption,
    require_serving,
    results,
    spread_error,
)

st.set_page_config(page_title="Uncertainty Analysis · MonsoonCast", layout="wide")
require_serving()
st.title("Uncertainty Analysis")
name = st.radio("Experiment", experiments(), horizontal=True, format_func=lambda n: f"Experiment {n}")
provenance_caption(name)
cal = results(name)["calibrated"]

st.subheader("Reliability: do forecast probabilities match observed frequencies?")
fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#c2c2c2"}, name="Perfect", hoverinfo="skip"))
for k, model in enumerate([m for m in cal if m != "persistence"]):
    rel = cal[model]["reliability"]
    pts = [(p, o, c) for p, o, c in zip(rel["mean_predicted"], rel["observed_frequency"], rel["count"]) if c >= 200 and p is not None]
    if pts:
        x, y, c = zip(*pts)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=f"{MODEL_LABELS.get(model, model)} (ECE {cal[model]['ece']:.4f})",
                                 line={"color": SERIES[k], "width": 2}, customdata=c, hovertemplate="forecast %{x:.3f}<br>observed %{y:.3f}<br>n=%{customdata:,}<extra></extra>"))
fig.update_layout(height=430, xaxis_title="Forecast probability", yaxis_title="Observed frequency", margin={"l": 10, "r": 10, "t": 10, "b": 10})
st.plotly_chart(fig, width="stretch")
st.caption("Bins with fewer than 200 cell-days are hidden. Calibrators were fitted on 2017–2019 only.")

unc = results(name)["uncalibrated_members"]
st.markdown("**Why calibrate?** Raw member outputs on the test years (not comparable as probabilities):")
st.dataframe(pd.DataFrame([{"Member (UNCALIBRATED)": MODEL_LABELS.get(m, m), "Brier": s["brier"], "BSS": s["bss_vs_climatology"], "ECE": s["ece"]} for m, s in unc.items()]),
             hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["Brier", "BSS", "ECE"]})

st.subheader("Member spread vs ensemble error")
tab = spread_error(name)
f = go.Figure(go.Scatter(x=tab["spread"], y=tab["abs_err"], mode="lines+markers", line={"color": SERIES[0], "width": 2},
                         customdata=tab["n"], hovertemplate="spread %{x:.4f}<br>mean error %{y:.4f}<br>n=%{customdata:,}<extra></extra>"))
f.update_layout(height=320, xaxis_title="Mean member spread (std of calibrated member probabilities), deciles", yaxis_title="Mean |probability − outcome|",
                margin={"l": 10, "r": 10, "t": 10, "b": 10})
st.plotly_chart(f, width="stretch")
st.caption("Test years. Larger member disagreement goes with larger forecast error, so spread is a usable warning sign.")

q = results(name).get("quantile_regression")
if q:
    st.subheader("Rainfall amount intervals (XGBoost quantile regression, 10–90%)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Coverage, all days", f"{q['coverage_all_days']:.1%}", "nominal 80%", delta_color="off")
    c2.metric("Coverage, wet days (≥ 1 mm)", f"{q['coverage_wet_days_ge1mm']:.1%}")
    c3.metric("Coverage, event days (≥ 50 mm)", f"{q['coverage_event_days']:.1%}")
    c4.metric("Mean interval width", f"{q['mean_width_mm']:.1f} mm")
    st.caption("Quantiles are sorted per cell-day, so intervals never cross. Intervals are for Experiment A's quantile model.")
