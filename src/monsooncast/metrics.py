"""Verification metrics and the spatial-date block bootstrap.

Probability scores: Brier, Brier Skill Score (vs smoothed climatology), log-loss, ROC-AUC,
PR-AUC (average precision), reliability curve + ECE.
Yes/no scores at a threshold: POD, FAR, CSI, ETS.

Bootstrap: all grid cells of a date are resampled together (keeps spatial correlation) in
blocks of consecutive dates within one season (keeps day-to-day persistence).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def contingency_scores(y: np.ndarray, yes: np.ndarray) -> dict[str, float]:
    y, yes = np.asarray(y, bool), np.asarray(yes, bool)
    hits, false_alarms = int(np.sum(y & yes)), int(np.sum(~y & yes))
    misses, n = int(np.sum(y & ~yes)), len(y)
    return _scores_from_counts(hits, false_alarms, misses, n)


def _scores_from_counts(hits: float, false_alarms: float, misses: float, n: float) -> dict[str, float]:
    pod = hits / (hits + misses) if hits + misses else np.nan
    far = false_alarms / (hits + false_alarms) if hits + false_alarms else np.nan
    csi = hits / (hits + false_alarms + misses) if hits + false_alarms + misses else np.nan
    random_hits = (hits + false_alarms) * (hits + misses) / n if n else 0.0
    denom = hits + false_alarms + misses - random_hits
    ets = (hits - random_hits) / denom if denom else np.nan
    return {"pod": pod, "far": far, "csi": csi, "ets": ets}


def average_precision(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    """PR-AUC as average precision (same definition as sklearn), with optional row weights."""
    order = np.argsort(-p, kind="mergesort")
    return _ap_sorted(y[order], p[order], None if w is None else w[order])


def _ap_sorted(y_s: np.ndarray, p_s: np.ndarray, w_s: np.ndarray | None, ends: np.ndarray | None = None) -> float:
    w_s = np.ones(len(y_s)) if w_s is None else w_s
    if ends is None:
        ends = np.r_[np.nonzero(np.diff(p_s))[0], len(p_s) - 1]  # last index of each tied group
    tp = np.cumsum(w_s * y_s)[ends]
    total = np.cumsum(w_s)[ends]
    if tp[-1] <= 0:
        return np.nan
    # Groups with zero total weight (possible in a bootstrap resample) add no recall: precision 0 there.
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Equal-width reliability bins and Expected Calibration Error."""
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    count = np.bincount(bins, minlength=n_bins)
    sum_p = np.bincount(bins, weights=p, minlength=n_bins)
    sum_y = np.bincount(bins, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p, obs = sum_p / count, sum_y / count
    ece = float(np.nansum(count / count.sum() * np.abs(obs - mean_p)))
    return {
        "mean_predicted": [None if np.isnan(v) else round(float(v), 5) for v in mean_p],
        "observed_frequency": [None if np.isnan(v) else round(float(v), 5) for v in obs],
        "count": count.tolist(),
        "ece": ece,
    }


def probability_scores(y: np.ndarray, p: np.ndarray, p_clim: np.ndarray, threshold: float, n_bins: int = 10) -> dict[str, Any]:
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    bs, bs_clim = brier(y, p), brier(y, p_clim)
    out: dict[str, Any] = {
        "brier": bs,
        "bss_vs_climatology": 1.0 - bs / bs_clim,
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
        "pr_auc": average_precision(y, p),
        "threshold": threshold,
    }
    out.update(contingency_scores(y, p >= threshold))
    rel = reliability(y, p, n_bins)
    out["ece"] = rel.pop("ece")
    out["reliability"] = rel
    return out


class DateBlockBootstrap:
    """Resample dates in blocks of `block_days` consecutive dates of the same year.

    Each resample gives a weight (count) per date; metrics are computed from per-date sums,
    so 500+ resamples over ~800k rows take seconds.
    """

    def __init__(self, dates: np.ndarray, n_boot: int = 500, block_days: int = 5, seed: int = 42):
        self.unique_dates, self.date_idx = np.unique(dates, return_inverse=True)
        years = self.unique_dates.astype("datetime64[Y]")
        m = len(self.unique_dates)
        starts = [i for i in range(m - block_days + 1) if years[i] == years[i + block_days - 1]]
        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(m / block_days))
        self.date_weights = np.zeros((n_boot, m))
        for b in range(n_boot):
            chosen = rng.choice(starts, size=n_blocks, replace=True)
            idx = (np.asarray(chosen)[:, None] + np.arange(block_days)).ravel()[:m]
            self.date_weights[b] = np.bincount(idx, minlength=m)

    def _per_date(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.date_idx, weights=values, minlength=len(self.unique_dates))

    def samples(self, y: np.ndarray, p: np.ndarray, p_clim: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
        """Bootstrap distributions of BSS, PR-AUC and CSI for one forecast."""
        y = y.astype(float)
        se, se_clim = self._per_date((p - y) ** 2), self._per_date((p_clim - y) ** 2)
        yes = p >= threshold
        hits, fa, miss = (self._per_date((y == 1) & yes), self._per_date((y == 0) & yes), self._per_date((y == 1) & ~yes))
        W = self.date_weights
        bss = 1.0 - (W @ se) / (W @ se_clim)
        H, F, M = W @ hits, W @ fa, W @ miss
        with np.errstate(invalid="ignore", divide="ignore"):
            csi = H / (H + F + M)
        order = np.argsort(-p, kind="mergesort")
        y_s, p_s, d_s = y[order], p[order], self.date_idx[order]
        ends = np.r_[np.nonzero(np.diff(p_s))[0], len(p_s) - 1]
        pr_auc = np.array([_ap_sorted(y_s, p_s, w[d_s], ends) for w in W])
        return {"bss_vs_climatology": bss, "pr_auc": pr_auc, "csi": csi}


def ci(samples: np.ndarray, alpha: float = 0.05) -> list[float]:
    s = samples[~np.isnan(samples)]
    return [float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))] if len(s) else [np.nan, np.nan]
