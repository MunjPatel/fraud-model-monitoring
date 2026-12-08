"""
recalibration.py — Post-drift recalibration / retrigger playbook.

Strategy: Mixed retrain (Period A + drift window labeled data) followed by
threshold re-estimation. Shows before/after precision@k comparison.

JPMorgan approach:
  1. Confirm drift via PSI + KS (done in drift_detector)
  2. Pull labeled samples from drift window (simulated here)
  3. Retrain on mixed data with higher weight on recent samples
  4. Reset threshold using new score distribution at same FPR anchor
  5. Validate on held-out period-B data
  6. Shadow-run before hard cutover
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

from src.config import (
    FEATURE_COLS, LABEL_COL, PRECISION_K_PCT,
    LGBM_N_ESTIMATORS, LGBM_LEARNING_RATE, LGBM_MAX_DEPTH, SEED,
)
from src.trainer import precision_at_k


@dataclass
class RecalibrationResult:
    # Before (original model on period B)
    before_auc: float
    before_ap: float
    before_precision_at_k: float
    before_threshold: float
    before_alert_volume: float          # per 1 000 txns

    # After (recalibrated model on period B)
    after_auc: float
    after_ap: float
    after_precision_at_k: float
    after_threshold: float
    after_alert_volume: float

    # Delta
    precision_recovery_pct: float       # (after - before) / before
    auc_improvement: float


def _alert_volume(scores: np.ndarray, threshold: float) -> float:
    return float((scores >= threshold).sum() / len(scores) * 1000)


def recalibrate(
    original_model: Any,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    drift_start_week: int,
    seed: int = SEED,
) -> tuple[Any, RecalibrationResult]:
    """
    Recalibrate model using mixed Period-A + drift-window data.

    Parameters
    ----------
    original_model : fitted LGBMClassifier
    df_a : Period A dataframe
    df_b : Period B dataframe (the drift window)
    drift_start_week : first week index of Period B
    seed : random seed

    Returns
    -------
    (recalibrated_model, RecalibrationResult)
    """
    # ── Split period B into retrain window (first 50%) and validation (last 50%) ──
    b_weeks = sorted(df_b["week"].unique())
    split_idx = len(b_weeks) // 2
    retrain_weeks = b_weeks[:split_idx]
    val_weeks = b_weeks[split_idx:]

    df_b_train = df_b[df_b["week"].isin(retrain_weeks)].copy()
    df_b_val = df_b[df_b["week"].isin(val_weeks)].copy()

    # ── Before: original model evaluated on period-B validation ──
    X_val = df_b_val[FEATURE_COLS].values
    y_val = df_b_val[LABEL_COL].values
    scores_before = original_model.predict_proba(X_val)[:, 1]

    # Reconstruct original threshold: 95th percentile of period-A scores
    X_a = df_a[FEATURE_COLS].values
    scores_a = original_model.predict_proba(X_a)[:, 1]
    orig_threshold = float(np.percentile(scores_a, 100 * (1 - PRECISION_K_PCT)))

    before_auc = roc_auc_score(y_val, scores_before)
    before_ap = average_precision_score(y_val, scores_before)
    before_pak = precision_at_k(y_val, scores_before, PRECISION_K_PCT)
    before_av = _alert_volume(scores_before, orig_threshold)

    # ── Build mixed training set (Period A + first 50% of B) ──
    # Upweight recent samples 2x to reflect new patterns
    df_mixed = pd.concat([df_a, df_b_train], ignore_index=True)
    sample_weights = np.where(
        df_mixed["week"].isin(retrain_weeks), 2.0, 1.0
    )

    X_mix = df_mixed[FEATURE_COLS].values
    y_mix = df_mixed[LABEL_COL].values
    neg, pos = (y_mix == 0).sum(), (y_mix == 1).sum()
    spw = neg / max(pos, 1)

    new_model = lgb.LGBMClassifier(
        n_estimators=LGBM_N_ESTIMATORS,
        learning_rate=LGBM_LEARNING_RATE,
        max_depth=LGBM_MAX_DEPTH,
        num_leaves=31,
        scale_pos_weight=spw,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        verbose=-1,
        n_jobs=-1,
    )
    new_model.fit(X_mix, y_mix, sample_weight=sample_weights)

    # New threshold: top-5% cut on mixed training scores
    scores_mix_new = new_model.predict_proba(X_mix)[:, 1]
    new_threshold = float(np.percentile(scores_mix_new, 100 * (1 - PRECISION_K_PCT)))

    # ── After: recalibrated model on same period-B validation ──
    scores_after = new_model.predict_proba(X_val)[:, 1]
    after_auc = roc_auc_score(y_val, scores_after)
    after_ap = average_precision_score(y_val, scores_after)
    after_pak = precision_at_k(y_val, scores_after, PRECISION_K_PCT)
    after_av = _alert_volume(scores_after, new_threshold)

    precision_recovery = (
        (after_pak - before_pak) / max(before_pak, 1e-9)
    )

    result = RecalibrationResult(
        before_auc=float(before_auc),
        before_ap=float(before_ap),
        before_precision_at_k=float(before_pak),
        before_threshold=float(orig_threshold),
        before_alert_volume=float(before_av),
        after_auc=float(after_auc),
        after_ap=float(after_ap),
        after_precision_at_k=float(after_pak),
        after_threshold=float(new_threshold),
        after_alert_volume=float(after_av),
        precision_recovery_pct=float(precision_recovery),
        auc_improvement=float(after_auc - before_auc),
    )

    return new_model, result
