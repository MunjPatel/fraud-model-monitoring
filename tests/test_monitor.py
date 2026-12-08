"""
test_monitor.py — Unit tests for monitoring metrics engine.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.monitor import (
    compute_psi,
    compute_ks,
    compute_precision_at_k,
    compute_alert_volume,
    monitor_windows,
    psi_status,
)
from src.data_generator import generate_all_periods
from src.trainer import fit_model
from src.config import PRECISION_K_PCT, PSI_WARN, PSI_ALERT


class TestPSI:

    def test_identical_distributions_zero_psi(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 2000)
        psi = compute_psi(x, x.copy())
        assert psi < 0.01, f"PSI of identical distributions should be ~0, got {psi:.4f}"

    def test_very_different_distributions_high_psi(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 2000)
        cur = rng.normal(5, 1, 2000)  # completely shifted
        psi = compute_psi(ref, cur)
        assert psi > PSI_ALERT, f"Heavily shifted dist should have PSI > {PSI_ALERT}, got {psi:.4f}"

    def test_psi_non_negative(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(0.5, 1.2, 500)
        psi = compute_psi(ref, cur)
        assert psi >= 0, f"PSI must be non-negative, got {psi:.4f}"

    def test_psi_status_bands(self):
        assert psi_status(0.05) == "stable"
        assert psi_status(0.15) == "monitor"
        assert psi_status(0.25) == "drift"
        assert psi_status(PSI_WARN) == "monitor"
        assert psi_status(PSI_ALERT) == "drift"

    def test_psi_different_sample_sizes(self):
        """PSI should still work with small sample sizes."""
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        cur = rng.normal(0.1, 1, 50)
        psi = compute_psi(ref, cur)
        assert psi >= 0

    def test_psi_with_lognormal(self):
        """Test PSI on lognormal (like transaction amounts)."""
        rng = np.random.default_rng(42)
        ref = rng.lognormal(4.5, 0.6, 2000)
        cur = rng.lognormal(5.5, 0.6, 2000)  # shifted
        psi = compute_psi(ref, cur)
        assert psi > 0.05, f"Shifted lognormal should have PSI > 0.05, got {psi:.4f}"


class TestKS:

    def test_same_distribution_high_pval(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 2000)
        y = rng.normal(0, 1, 2000)
        stat, pval = compute_ks(x, y)
        assert pval > 0.05, f"Same distribution should have KS p > 0.05, got {pval:.4f}"

    def test_different_distribution_low_pval(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 2000)
        y = rng.normal(5, 1, 2000)
        stat, pval = compute_ks(x, y)
        assert pval < 0.001, f"Shifted distribution should have KS p < 0.001, got {pval:.4f}"
        assert stat > 0.5, f"KS stat should be high for clearly different dists, got {stat:.4f}"

    def test_ks_stat_in_range(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 500)
        y = rng.normal(0.3, 1, 500)
        stat, pval = compute_ks(x, y)
        assert 0 <= stat <= 1
        assert 0 <= pval <= 1


class TestPrecisionAtK:

    def test_all_fraud_at_top_perfect_precision(self):
        # First k% are all fraud
        n = 1000
        k_pct = 0.05
        y = np.zeros(n, dtype=int)
        scores = np.zeros(n)
        n_top = int(n * k_pct)
        y[:n_top] = 1
        scores[:n_top] = 1.0
        pak = compute_precision_at_k(y, scores, k_pct)
        assert abs(pak - 1.0) < 1e-9, f"Expected pak=1.0, got {pak}"

    def test_no_fraud_at_top_zero_precision(self):
        n = 1000
        k_pct = 0.05
        y = np.zeros(n, dtype=int)
        scores = np.zeros(n)
        n_top = int(n * k_pct)
        # All fraud at bottom
        y[-n_top:] = 1
        scores[-n_top:] = -0.1  # lower scores
        pak = compute_precision_at_k(y, scores, k_pct)
        assert pak == 0.0, f"Expected pak=0.0, got {pak}"

    def test_random_precision_between_0_1(self):
        rng = np.random.default_rng(42)
        y = rng.binomial(1, 0.025, 2000)
        scores = rng.uniform(0, 1, 2000)
        pak = compute_precision_at_k(y, scores, 0.05)
        assert 0 <= pak <= 1


class TestAlertVolume:

    def test_all_above_threshold(self):
        scores = np.ones(1000)
        threshold = 0.5
        av = compute_alert_volume(scores, threshold)
        assert abs(av - 1000.0) < 1e-6

    def test_none_above_threshold(self):
        scores = np.zeros(1000)
        threshold = 0.5
        av = compute_alert_volume(scores, threshold)
        assert av == 0.0

    def test_half_above(self):
        scores = np.array([1.0] * 500 + [0.0] * 500)
        av = compute_alert_volume(scores, 0.5)
        assert abs(av - 500.0) < 1e-6


class TestMonitorWindows:
    """Integration test: run monitor on real generated data."""

    @pytest.fixture(scope="class")
    def setup(self):
        df_a, df_b = generate_all_periods(seed=42)
        train = fit_model(df_a, seed=42)
        mon = monitor_windows(
            model=train.model,
            df_a=df_a,
            df_b=df_b,
            threshold=train.threshold_p5,
            baseline_precision_at_k=train.precision_at_k,
        )
        return mon, train

    def test_monitor_shape(self, setup):
        mon, train = setup
        from src.config import PERIOD_A_WEEKS, PERIOD_B_WEEKS
        assert len(mon) == PERIOD_A_WEEKS + PERIOD_B_WEEKS

    def test_monitor_has_required_columns(self, setup):
        mon, _ = setup
        required = [
            "week", "period", "score_psi", "ks_stat", "ks_pval",
            "precision_at_k", "alert_volume",
        ]
        for col in required:
            assert col in mon.columns, f"Missing column: {col}"

    def test_period_b_higher_psi_than_a(self, setup):
        mon, _ = setup
        psi_a_mean = mon[mon["period"] == "A"]["score_psi"].mean()
        psi_b_mean = mon[mon["period"] == "B"]["score_psi"].mean()
        assert psi_b_mean > psi_a_mean, \
            f"Period B PSI ({psi_b_mean:.4f}) should exceed Period A ({psi_a_mean:.4f})"

    def test_period_b_drift_signals_present(self, setup):
        """
        Period B should show meaningful drift vs Period A.
        Drift manifests as higher PSI and/or KS signal, and possibly
        alert volume changes. With a near-perfect model the precision@k
        may not drop (the model stays discriminative) but the distributions
        shift — that is what PSI/KS measure.
        """
        mon, _ = setup
        # Score PSI should be higher in Period B than Period A on average
        psi_a_mean = mon[mon["period"] == "A"]["score_psi"].mean()
        psi_b_mean = mon[mon["period"] == "B"]["score_psi"].mean()
        assert psi_b_mean > psi_a_mean, \
            f"Period B PSI ({psi_b_mean:.4f}) should exceed Period A ({psi_a_mean:.4f})"

        # KS statistic should be higher in Period B (more distributional shift)
        ks_a_mean = mon[mon["period"] == "A"]["ks_stat"].mean()
        ks_b_mean = mon[mon["period"] == "B"]["ks_stat"].mean()
        assert ks_b_mean > ks_a_mean, \
            f"Period B KS ({ks_b_mean:.4f}) should exceed Period A ({ks_a_mean:.4f})"

    def test_psi_values_non_negative(self, setup):
        mon, _ = setup
        psi_cols = [c for c in mon.columns if c.startswith("psi_")] + ["score_psi"]
        for col in psi_cols:
            assert (mon[col] >= 0).all(), f"Column {col} has negative PSI values"
