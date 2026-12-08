"""
trainer.py — Train a LightGBM fraud scorer on Period-A data.

Returns a fitted model + baseline performance metrics used as the
monitoring reference window.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score,
)

from src.config import (
    FEATURE_COLS, LABEL_COL,
    LGBM_N_ESTIMATORS, LGBM_LEARNING_RATE, LGBM_MAX_DEPTH,
    PRECISION_K_PCT, SEED,
)


@dataclass
class TrainingResult:
    model: Any                       # fitted LGBMClassifier
    auc: float
    ap: float
    precision_at_k: float            # on holdout
    threshold_p5: float              # score percentile at top-5% cut
    feature_importance: pd.Series
    baseline_score_stats: dict       # mean/std of scores on training data


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k_pct: float) -> float:
    """Fraction of fraud in the top-k% by score."""
    n_flag = max(1, int(len(scores) * k_pct))
    top_idx = np.argsort(scores)[::-1][:n_flag]
    return float(y_true[top_idx].mean())


def fit_model(
    df_train: pd.DataFrame,
    seed: int = SEED,
) -> TrainingResult:
    """Fit LGBMClassifier with 5-fold CV, return best model."""
    X = df_train[FEATURE_COLS].values
    y = df_train[LABEL_COL].values

    # scale_pos_weight for imbalance
    neg, pos = (y == 0).sum(), (y == 1).sum()
    spw = neg / max(pos, 1)

    model = lgb.LGBMClassifier(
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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_scores = np.zeros(len(y))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        model.fit(
            X[tr_idx], y[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)],
        )
        oof_scores[val_idx] = model.predict_proba(X[val_idx])[:, 1]

    auc = roc_auc_score(y, oof_scores)
    ap = average_precision_score(y, oof_scores)
    p_at_k = precision_at_k(y, oof_scores, PRECISION_K_PCT)

    # Fit final model on full training data
    model.fit(X, y)

    # Determine score-based threshold (top-5% cut on training)
    final_scores = model.predict_proba(X)[:, 1]
    threshold_p5 = float(np.percentile(final_scores, 100 * (1 - PRECISION_K_PCT)))

    fi = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLS,
        name="importance",
    ).sort_values(ascending=False)

    baseline_stats = {
        "mean": float(final_scores.mean()),
        "std": float(final_scores.std()),
        "p50": float(np.percentile(final_scores, 50)),
        "p90": float(np.percentile(final_scores, 90)),
        "p95": float(np.percentile(final_scores, 95)),
        "p99": float(np.percentile(final_scores, 99)),
    }

    return TrainingResult(
        model=model,
        auc=auc,
        ap=ap,
        precision_at_k=p_at_k,
        threshold_p5=threshold_p5,
        feature_importance=fi,
        baseline_score_stats=baseline_stats,
    )
