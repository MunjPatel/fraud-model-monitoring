"""
test_data_generator.py — Unit tests for synthetic data generation.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import (
    generate_all_periods,
    generate_period,
    engineer_features,
    PERIOD_A_CONFIG,
    PERIOD_B_CONFIG,
)
from src.config import FEATURE_COLS, LABEL_COL, PERIOD_A_WEEKS, PERIOD_B_WEEKS


class TestDataGeneration:

    def test_period_shapes(self):
        df_a, df_b = generate_all_periods(seed=42)
        assert len(df_a) == PERIOD_A_WEEKS * PERIOD_A_CONFIG.txn_per_week
        assert len(df_b) == PERIOD_B_WEEKS * PERIOD_B_CONFIG.txn_per_week

    def test_feature_columns_present(self):
        df_a, _ = generate_all_periods(seed=42)
        for col in FEATURE_COLS:
            assert col in df_a.columns, f"Feature column missing: {col}"

    def test_label_column_binary(self):
        df_a, df_b = generate_all_periods(seed=42)
        for df, name in [(df_a, "A"), (df_b, "B")]:
            assert set(df[LABEL_COL].unique()).issubset({0, 1}), \
                f"Period {name}: label not binary"

    def test_fraud_rate_in_range(self):
        df_a, df_b = generate_all_periods(seed=42)
        rate_a = df_a[LABEL_COL].mean()
        rate_b = df_b[LABEL_COL].mean()
        assert 0.01 <= rate_a <= 0.10, f"Period A fraud rate out of range: {rate_a:.4f}"
        assert 0.01 <= rate_b <= 0.10, f"Period B fraud rate out of range: {rate_b:.4f}"

    def test_period_b_drift_direction(self):
        """Period B fraudsters should have higher avg amounts than Period A fraudsters."""
        df_a, df_b = generate_all_periods(seed=42)
        fraud_a_amount = df_a[df_a[LABEL_COL] == 1]["amount"].mean()
        fraud_b_amount = df_b[df_b[LABEL_COL] == 1]["amount"].mean()
        assert fraud_b_amount > fraud_a_amount * 1.5, \
            f"Expected Period B fraud amount > 1.5x Period A: {fraud_b_amount:.1f} vs {fraud_a_amount:.1f}"

    def test_period_b_international_spike(self):
        """Period B fraudsters should have much higher international rate."""
        df_a, df_b = generate_all_periods(seed=42)
        intl_a = df_a[df_a[LABEL_COL] == 1]["is_international"].mean()
        intl_b = df_b[df_b[LABEL_COL] == 1]["is_international"].mean()
        assert intl_b > intl_a * 1.5, \
            f"Expected Period B intl rate > 1.5x Period A: {intl_b:.3f} vs {intl_a:.3f}"

    def test_no_nulls(self):
        df_a, df_b = generate_all_periods(seed=42)
        assert df_a.isnull().sum().sum() == 0, "Period A has null values"
        assert df_b.isnull().sum().sum() == 0, "Period B has null values"

    def test_feature_engineering(self):
        df, _ = generate_all_periods(seed=42)
        assert "amount_log" in df.columns
        assert "hour_sin" in df.columns
        assert "hour_cos" in df.columns
        assert (df["amount_log"] >= 0).all(), "amount_log should be >= 0"
        # hour_sin / hour_cos should be in [-1, 1]
        assert (df["hour_sin"].abs() <= 1.0 + 1e-9).all()
        assert (df["hour_cos"].abs() <= 1.0 + 1e-9).all()

    def test_week_indices(self):
        df_a, df_b = generate_all_periods(seed=42)
        assert df_a["week"].min() == 0
        assert df_a["week"].max() == PERIOD_A_WEEKS - 1
        assert df_b["week"].min() == PERIOD_A_WEEKS
        assert df_b["week"].max() == PERIOD_A_WEEKS + PERIOD_B_WEEKS - 1

    def test_reproducibility(self):
        df_a1, _ = generate_all_periods(seed=99)
        df_a2, _ = generate_all_periods(seed=99)
        pd.testing.assert_frame_equal(df_a1, df_a2)

    def test_different_seeds_differ(self):
        df_a1, _ = generate_all_periods(seed=1)
        df_a2, _ = generate_all_periods(seed=2)
        assert not df_a1["amount"].equals(df_a2["amount"])
