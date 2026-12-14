"""MonsoonCast dashboard — home page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXPERIMENT_LABELS,
    MODEL_LABELS,
    experiments,
    provenance_caption,
    require_serving,
    results,
)

st.set_page_config(page_title="MonsoonCast", page_icon="🌧️", layout="wide")
require_serving()

st.title("MonsoonCast")
st.markdown(
    "**Probability of next-day heavy rainfall (≥ 50 mm/day)** for every 0.25° grid cell of the Central India "
    "core monsoon zone during June–September, learned from **IMD observed gridded rainfall (2001–2025)**."
)
provenance_caption()

a = results("A")
ens, clim = a["calibrated"]["ensemble"], a["calibrated"]["climatology"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test-period event rate", f"{a['base_rates']['test']:.1%}", help="Share of cell-days with ≥ 50 mm on the next day, 2020–2025")
c2.metric("Brier skill vs climatology", f"{ens['bss_vs_climatology']:.3f}",
          help=f"95% CI {ens['bss_vs_climatology_ci95'][0]:.3f} to {ens['bss_vs_climatology_ci95'][1]:.3f}. 0 = no better than the smoothed climatology.")
c3.metric("PR-AUC (ensemble)", f"{ens['pr_auc']:.3f}", f"climatology {clim['pr_auc']:.3f}", delta_color="off")
c4.metric("CSI at chosen threshold", f"{ens['csi']:.3f}", f"POD {ens['pod']:.2f} · FAR {ens['far']:.2f}", delta_color="off")

st.subheader("Test-year scores (2020–2025, used once)")
rows = []
for name in experiments():
    for model, s in results(name)["calibrated"].items():
        rows.append({
            "Experiment": name, "Forecast": MODEL_LABELS.get(model, model),
            "BSS vs clim.": s["bss_vs_climatology"],
            "BSS 95% CI": f"[{s['bss_vs_climatology_ci95'][0]:.3f}, {s['bss_vs_climatology_ci95'][1]:.3f}]",
            "PR-AUC": s["pr_auc"], "ROC-AUC": s["roc_auc"], "CSI": s["csi"], "ECE": s["ece"],
        })
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["BSS vs clim.", "PR-AUC", "ROC-AUC", "CSI"]} | {"ECE": st.column_config.NumberColumn(format="%.4f")})

st.markdown(
    "\n".join(f"- **{EXPERIMENT_LABELS[n]}**" for n in experiments())
    + "\n\nAll probabilities are **calibrated** on 2017–2019 (isotonic regression) and the ensemble is the plain "
    "average of the calibrated members. Pages: **Forecast Explorer** (daily forecast maps), **Model Comparison** "
    "(A vs B, per year, feature importance), **Uncertainty Analysis** (reliability, spread, rain intervals)."
)
st.info(
    "Limitations: predictors are antecedent rainfall (plus reanalysis in B); gridded data smooth local extremes; "
    "only six test seasons; this is a research model, **not an operational forecast**."
)
