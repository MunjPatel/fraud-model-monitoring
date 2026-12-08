"""
data_generator.py — Synthetic fraud data for two temporal periods.

Period A (baseline):
    Normal consumer spending patterns, 2.5% fraud rate.
    Fraudsters: small-to-mid amounts, rapid velocity, domestic.

Period B (concept drift):
    Fraudsters adapt — larger amounts, slower velocity (evades rules),
    spike in international transactions, new merchant categories.
    Legitimate users also drift (seasonal spend shift).
    The period-A model becomes blind to new fraud patterns.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal

from src.config import (
    SEED, TXN_PER_WEEK, FRAUD_RATE_A, FRAUD_RATE_B,
    PERIOD_A_WEEKS, PERIOD_B_WEEKS, FEATURE_COLS, LABEL_COL,
)


@dataclass
class PeriodConfig:
    n_weeks: int
    txn_per_week: int
    fraud_rate: float
    # Legitimate user distributions
    amount_mean_legit: float = 85.0
    amount_std_legit: float = 60.0
    hour_mean_legit: float = 13.0        # midday peak
    hour_std_legit: float = 4.0
    intl_rate_legit: float = 0.08        # 8% international
    velocity_mean_legit: float = 0.3
    merchant_risk_mean_legit: float = 0.15
    card_age_mean: float = 800.0
    days_since_last_mean: float = 3.5
    # Fraudster distributions
    amount_mean_fraud: float = 220.0
    amount_std_fraud: float = 120.0
    hour_mean_fraud: float = 2.5         # late-night
    hour_std_fraud: float = 3.0
    intl_rate_fraud: float = 0.35
    velocity_mean_fraud: float = 2.8     # high velocity
    merchant_risk_mean_fraud: float = 0.65
    card_age_mean_fraud: float = 180.0
    days_since_last_fraud: float = 0.5
    seed_offset: int = 0


PERIOD_A_CONFIG = PeriodConfig(
    n_weeks=PERIOD_A_WEEKS,
    txn_per_week=TXN_PER_WEEK,
    fraud_rate=FRAUD_RATE_A,
    seed_offset=0,
)

# Period B: concept drift — fraudsters changed behavior
PERIOD_B_CONFIG = PeriodConfig(
    n_weeks=PERIOD_B_WEEKS,
    txn_per_week=TXN_PER_WEEK,
    fraud_rate=FRAUD_RATE_B,
    # Legit users: seasonal spend up (holiday), more international
    amount_mean_legit=105.0,
    amount_std_legit=75.0,
    hour_mean_legit=14.0,
    hour_std_legit=4.5,
    intl_rate_legit=0.14,         # more travel
    velocity_mean_legit=0.35,
    merchant_risk_mean_legit=0.18,
    card_age_mean=820.0,
    days_since_last_mean=3.0,
    # Fraudsters now: LARGER amounts, LOWER velocity (evading velocity rules),
    # MUCH more international, NEW merchant categories
    amount_mean_fraud=480.0,       # ↑ large purchases
    amount_std_fraud=200.0,
    hour_mean_fraud=22.0,          # evening, not late-night
    hour_std_fraud=2.0,
    intl_rate_fraud=0.72,          # ↑ international spike
    velocity_mean_fraud=0.9,       # ↓ slow down velocity to evade rules
    merchant_risk_mean_fraud=0.45, # ↓ using lower-risk merchants (blend in)
    card_age_mean_fraud=350.0,     # slightly older cards
    days_since_last_fraud=1.8,
    seed_offset=10_000,
)


def _generate_week(
    week_idx: int,
    cfg: PeriodConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate one week's worth of transactions."""
    n = cfg.txn_per_week
    n_fraud = int(n * cfg.fraud_rate)
    n_legit = n - n_fraud

    rows = []
    for label, count, is_fraud in [(0, n_legit, False), (1, n_fraud, True)]:
        if count == 0:
            continue
        if not is_fraud:
            amounts = rng.lognormal(
                mean=np.log(max(cfg.amount_mean_legit, 1)),
                sigma=0.6, size=count
            ).clip(1, 5000)
            hours = rng.normal(cfg.hour_mean_legit, cfg.hour_std_legit, count) % 24
            intl = rng.binomial(1, cfg.intl_rate_legit, count)
            vel = rng.exponential(cfg.velocity_mean_legit, count).clip(0, 20)
            merch_risk = rng.beta(1.5, 8, count) * 0.5
            card_age = rng.normal(cfg.card_age_mean, 300, count).clip(1, 5000)
            days_last = rng.exponential(cfg.days_since_last_mean, count).clip(0, 90)
        else:
            amounts = rng.lognormal(
                mean=np.log(max(cfg.amount_mean_fraud, 1)),
                sigma=0.65, size=count
            ).clip(5, 10000)
            hours = rng.normal(cfg.hour_mean_fraud, cfg.hour_std_fraud, count) % 24
            intl = rng.binomial(1, cfg.intl_rate_fraud, count)
            vel = rng.exponential(cfg.velocity_mean_fraud, count).clip(0, 50)
            merch_risk = rng.beta(4, 4, count) * cfg.merchant_risk_mean_fraud * 2
            merch_risk = merch_risk.clip(0, 1)
            card_age = rng.exponential(cfg.card_age_mean_fraud, count).clip(1, 3000)
            days_last = rng.exponential(cfg.days_since_last_fraud, count).clip(0, 30)

        df_part = pd.DataFrame({
            "amount": amounts,
            "hour": hours,
            "is_international": intl.astype(int),
            "velocity_1h": vel,
            "merchant_risk": merch_risk.clip(0, 1),
            "card_age_days": card_age,
            "days_since_last_tx": days_last,
            LABEL_COL: label,
        })
        rows.append(df_part)

    week_df = pd.concat(rows, ignore_index=True)
    # shuffle
    week_df = week_df.sample(frac=1, random_state=int(rng.integers(0, 99999))).reset_index(drop=True)
    week_df["week"] = week_idx
    return week_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features used by the model."""
    out = df.copy()
    out["amount_log"] = np.log1p(out["amount"])
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    return out


def generate_period(
    cfg: PeriodConfig,
    global_week_offset: int = 0,
    seed: int = SEED,
) -> pd.DataFrame:
    """Generate all weeks for a period."""
    rng = np.random.default_rng(seed + cfg.seed_offset)
    frames = []
    for w in range(cfg.n_weeks):
        wdf = _generate_week(global_week_offset + w, cfg, rng)
        frames.append(wdf)
    df = pd.concat(frames, ignore_index=True)
    df = engineer_features(df)
    return df


def generate_all_periods(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (period_a_df, period_b_df)."""
    df_a = generate_period(PERIOD_A_CONFIG, global_week_offset=0, seed=seed)
    df_b = generate_period(PERIOD_B_CONFIG, global_week_offset=PERIOD_A_WEEKS, seed=seed)
    return df_a, df_b
