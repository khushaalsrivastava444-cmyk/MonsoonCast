"""Rainfall Explorer: pick a test-period day and compare forecast probabilities with what happened."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    BLUES,
    experiments,
    grid,
    predictions,
    provenance_caption,
    require_serving,
    results,
)

st.set_page_config(page_title="Rainfall Explorer · MonsoonCast", layout="wide")
require_serving()
st.title("Rainfall Explorer")
provenance_caption()

df = predictions()
dates = sorted(df["date"].dt.date.unique())
default = df.groupby("date")["target_rain"].apply(lambda s: (s >= 50).sum()).idxmax().date()  # a day with many events
day = st.date_input("Issue date (forecast made at 08:30 IST on this day, for the next 24 h)", value=default,
                    min_value=dates[0], max_value=dates[-1])
if day not in set(dates):
    st.warning("Only 1 June – 29 September of 2020–2025 are in the test period. Pick another date.")
    st.stop()
exp = st.radio("Model", experiments(), horizontal=True, format_func=lambda n: f"Experiment {n}")
sub = df[df["date"].dt.date == day]
threshold = results(exp)["thresholds"]["ensemble"]


def heatmap(values, title, zmax, colorscale, unit):
    g = grid(sub, values)
    fig = go.Figure(go.Heatmap(z=g.values, x=g.columns, y=g.index, colorscale=colorscale, zmin=0, zmax=zmax,
                               colorbar={"title": unit}, hovertemplate="%{y:.2f}°N %{x:.2f}°E<br>%{z:.2f} " + unit + "<extra></extra>"))
    fig.update_layout(title=title, height=420, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                      yaxis={"scaleanchor": "x", "title": "Latitude °N"}, xaxis={"title": "Longitude °E"})
    return fig


c1, c2 = st.columns(2)
c1.plotly_chart(heatmap(f"p_{exp}", f"Forecast probability of ≥ 50 mm (Exp. {exp})", max(0.3, float(sub[f'p_{exp}'].max())), BLUES, "prob."), width="stretch")
c2.plotly_chart(heatmap("target_rain", "Observed next-day rainfall (IMD)", 150, BLUES, "mm"), width="stretch")

events = int((sub["target_rain"] >= 50).sum())
flagged = sub[f"p_{exp}"] >= threshold
hits = int((flagged & (sub["target_rain"] >= 50)).sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cells with ≥ 50 mm next day", events)
m2.metric("Cells flagged (prob ≥ threshold)", int(flagged.sum()), help=f"Threshold {threshold:.3f}, chosen on 2017–2019 to maximise CSI")
m3.metric("Hits", hits)
m4.metric("Rain on issue day, box mean", f"{sub['rain_d0'].mean():.1f} mm")
st.caption("Grey/white cells = probability near zero. The issue-day rainfall field is the main predictor; compare with the left map.")
st.plotly_chart(heatmap("rain_d0", "Observed rainfall on the issue day (predictor)", 150, BLUES, "mm"), width="stretch")
