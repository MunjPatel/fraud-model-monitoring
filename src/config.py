"""
config.py — Project-wide constants for Fraud Model Monitoring Lab.
"""
from __future__ import annotations
from dataclasses import dataclass, field


# ── Simulation parameters ──────────────────────────────────────────────────
SEED = 42

# Period A: clean baseline (13 weekly windows ≈ 3 months)
PERIOD_A_WEEKS = 13
# Period B: concept drift (13 weekly windows ≈ 3 months)
PERIOD_B_WEEKS = 13

TXN_PER_WEEK = 2_000          # transactions per weekly window
FRAUD_RATE_A = 0.025           # 2.5% baseline fraud rate
FRAUD_RATE_B = 0.030           # slight uptick during drift (new attack wave)

# Drift injection switches
DRIFT_START_WEEK = PERIOD_A_WEEKS  # first period-B week index (0-based global)

# Model training
LGBM_N_ESTIMATORS = 200
LGBM_LEARNING_RATE = 0.05
LGBM_MAX_DEPTH = 4

# Monitoring thresholds
PSI_WARN = 0.10    # yellow
PSI_ALERT = 0.20   # red — significant drift per industry standard
KS_ALPHA = 0.05    # KS p-value threshold
PRECISION_K_PCT = 0.05        # top-5% of scores flagged
PRECISION_DECAY_THRESHOLD = 0.20  # 20% relative drop triggers alert
ALERT_VOLUME_SPIKE = 1.50     # 50% increase in alert volume triggers incident

# Features used by the model
FEATURE_COLS = [
    "amount_log",
    "hour_sin",
    "hour_cos",
    "days_since_last_tx",
    "merchant_risk",
    "velocity_1h",
    "card_age_days",
    "is_international",
]

LABEL_COL = "is_fraud"
