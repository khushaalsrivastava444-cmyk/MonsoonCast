"""Forecast Explorer: pick a test-period day and look at the forecast probability maps.

Only forecasts are shown. Observed IMD rainfall is not redistributed, so verification appears as
scores and skill maps (Model Comparison page), not as observed-rain maps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    BLUES,
    DIVERGING,
    experiments,
    grid,
    predictions,
    provenance_caption,
    require_serving,
    results,
)

st.set_page_config(page_title="Forecast Explorer · MonsoonCast", layout="wide")
require_serving()
st.title("Forecast Explorer")

df = predictions()
exps = experiments()
dates = sorted(df["date"].dt.date.unique())
default = df.groupby("date")["p_A"].mean().idxmax().date()  # the day with the highest mean forecast probability
day = st.date_input("Issue date (forecast made at 08:30 IST on this day, for the next 24 h)", value=default,
                    min_value=dates[0], max_value=dates[-1])
if day not in set(dates):
    st.warning("Only 1 June – 29 September of 2020–2025 are in the test period. Pick another date.")
    st.stop()
exp = st.radio("Model", exps, horizontal=True, format_func=lambda n: f"Experiment {n}")
provenance_caption(exp)
sub = df[df["date"].dt.date == day]
threshold = results(exp)["thresholds"]["ensemble"]


def heatmap(values, title, zmin, zmax, colorscale, unit):
    g = grid(sub, values)
    fig = go.Figure(go.Heatmap(z=g.values, x=g.columns, y=g.index, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               colorbar={"title": unit}, hovertemplate="%{y:.2f}°N %{x:.2f}°E<br>%{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=420, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                      yaxis={"scaleanchor": "x", "title": "Latitude °N"}, xaxis={"title": "Longitude °E"})
    return fig


pmax = max(0.3, float(sub[f"p_{exp}"].max()))
c1, c2 = st.columns(2)
c1.plotly_chart(heatmap(f"p_{exp}", f"Forecast probability of ≥ 50 mm (Exp. {exp})", 0, pmax, BLUES, "prob."), width="stretch")
c2.plotly_chart(heatmap("p_climatology", "Climatology baseline for this date", 0, pmax, BLUES, "prob."), width="stretch")

flagged = sub[f"p_{exp}"] >= threshold
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cells flagged (prob ≥ threshold)", int(flagged.sum()), help=f"Threshold {threshold:.3f}, chosen on the calibration years to maximise CSI")
m2.metric("Highest cell probability", f"{sub[f'p_{exp}'].max():.2f}")
m3.metric("Mean probability, box", f"{sub[f'p_{exp}'].mean():.3f}")
m4.metric("Mean climatology, box", f"{sub['p_climatology'].mean():.3f}")

c3, c4 = st.columns(2)
c3.plotly_chart(heatmap(f"spread_{exp}", "Member disagreement (std of calibrated member probabilities)", 0,
                        max(0.05, float(sub[f"spread_{exp}"].max())), BLUES, "std"), width="stretch")
if {"A", "B"} <= set(exps):
    sub = sub.assign(diff=sub["p_B"] - sub["p_A"])
    lim = max(0.02, float(sub["diff"].abs().max()))
    c4.plotly_chart(heatmap("diff", "Experiment B − A probability (effect of ERA5 predictors)", -lim, lim, DIVERGING, "Δ prob."), width="stretch")
st.caption("How good are these probabilities? See Model Comparison (scores and per-cell skill) and Uncertainty Analysis (reliability).")
