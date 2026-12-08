"""
monitor.py — Monitoring metrics engine.

Computes per-window (weekly) metrics:
  • PSI  (Population Stability Index) on each feature + score
  • KS   (Kolmogorov–Smirnov) on score distribution vs reference
  • Precision@k decay  (top-5% flagged, what fraction are fraud?)
  • Alert volume  (# transactions flagged per 1 000 txns)

PSI bands (industry standard):
  < 0.10 → stable
  0.10–0.20 → monitor
  > 0.20 → significant drift → retrigger
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Any

from scipy.stats import ks_2samp

from src.config import (
    FEATURE_COLS, LABEL_COL, PRECISION_K_PCT,
    PSI_WARN, PSI_ALERT,
)


# ── PSI ────────────────────────────────────────────────────────────────────

def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """
    Population Stability Index.
    PSI = Σ (Pact - Pexp) * ln(Pact / Pexp)
    """
    # Bin edges from reference
    bins = np.percentile(reference, np.linspace(0, 100, n_bins + 1))
    bins[0] -= eps
    bins[-1] += eps
    bins = np.unique(bins)  # deduplicate

    ref_counts = np.histogram(reference, bins=bins)[0]
    cur_counts = np.histogram(current, bins=bins)[0]

    ref_pct = ref_counts / (ref_counts.sum() + eps)
    cur_pct = cur_counts / (cur_counts.sum() + eps)

    # Avoid log(0)
    ref_pct = np.where(ref_pct == 0, eps, ref_pct)
    cur_pct = np.where(cur_pct == 0, eps, cur_pct)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def psi_status(psi: float) -> str:
    if psi < PSI_WARN:
        return "stable"
    elif psi < PSI_ALERT:
        return "monitor"
    else:
        return "drift"


# ── KS test ────────────────────────────────────────────────────────────────

def compute_ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Return (ks_statistic, p_value)."""
    stat, pval = ks_2samp(reference, current)
    return float(stat), float(pval)


# ── Precision@k ────────────────────────────────────────────────────────────

def compute_precision_at_k(
    y_true: np.ndarray,
    scores: np.ndarray,
    k_pct: float = PRECISION_K_PCT,
) -> float:
    n_flag = max(1, int(len(scores) * k_pct))
    top_idx = np.argsort(scores)[::-1][:n_flag]
    return float(np.mean(y_true[top_idx]))


# ── Alert volume ────────────────────────────────────────────────────────────

def compute_alert_volume(scores: np.ndarray, threshold: float) -> float:
    """Number of alerts per 1 000 transactions."""
    n_flagged = (scores >= threshold).sum()
    return float(n_flagged / len(scores) * 1000)


# ── Window monitoring ──────────────────────────────────────────────────────

@dataclass
class WeeklyMetrics:
    week: int
    period: str           # "A" or "B"
    n_txns: int
    n_fraud: int
    fraud_rate: float
    # PSI per feature + score
    feature_psi: dict[str, float] = field(default_factory=dict)
    score_psi: float = 0.0
    # KS on score distribution
    ks_stat: float = 0.0
    ks_pval: float = 1.0
    # Model performance
    precision_at_k: float = 0.0
    alert_volume: float = 0.0        # per 1 000 txns
    # Drift flags
    any_feature_drift: bool = False
    score_drift: bool = False
    model_degraded: bool = False
    alert_spike: bool = False


def monitor_windows(
    model: Any,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    threshold: float,
    baseline_precision_at_k: float,
) -> pd.DataFrame:
    """
    Run monitoring across all weekly windows.

    Reference for PSI / KS = all of Period A.
    Returns a DataFrame of WeeklyMetrics.
    """
    # Reference distributions
    ref_scores = model.predict_proba(df_a[FEATURE_COLS].values)[:, 1]
    ref_feature_arrs = {col: df_a[col].values for col in FEATURE_COLS}

    rows: list[dict] = []

    for period_label, df in [("A", df_a), ("B", df_b)]:
        for week in sorted(df["week"].unique()):
            wdf = df[df["week"] == week].copy()
            scores = model.predict_proba(wdf[FEATURE_COLS].values)[:, 1]
            y = wdf[LABEL_COL].values

            # PSI per feature
            feat_psi = {}
            any_drift = False
            for col in FEATURE_COLS:
                psi_val = compute_psi(ref_feature_arrs[col], wdf[col].values)
                feat_psi[col] = round(psi_val, 4)
                if psi_val >= PSI_ALERT:
                    any_drift = True

            # PSI on scores
            s_psi = compute_psi(ref_scores, scores)
            score_drift_flag = s_psi >= PSI_ALERT

            # KS on scores
            ks_stat, ks_pval = compute_ks(ref_scores, scores)

            # Precision@k
            pak = compute_precision_at_k(y, scores)

            # Alert volume
            av = compute_alert_volume(scores, threshold)

            # Degradation flags
            # Model degraded if precision@k drops >20% relative from baseline
            baseline_pak = baseline_precision_at_k
            degraded = baseline_pak > 0 and (
                (baseline_pak - pak) / baseline_pak
            ) >= 0.20

            # Alert spike vs Period A mean (computed inline)
            baseline_av = compute_alert_volume(ref_scores, threshold)
            alert_spike = av >= baseline_av * 1.50

            rows.append({
                "week": int(week),
                "period": period_label,
                "n_txns": len(wdf),
                "n_fraud": int(y.sum()),
                "fraud_rate": float(y.mean()),
                **{f"psi_{col}": v for col, v in feat_psi.items()},
                "score_psi": round(s_psi, 4),
                "ks_stat": round(ks_stat, 4),
                "ks_pval": round(ks_pval, 4),
                "precision_at_k": round(pak, 4),
                "alert_volume": round(av, 2),
                "baseline_alert_volume": round(baseline_av, 2),
                "baseline_precision_at_k": round(baseline_pak, 4),
                "any_feature_drift": any_drift,
                "score_drift": score_drift_flag,
                "model_degraded": degraded,
                "alert_spike": alert_spike,
            })

    return pd.DataFrame(rows)
