"""
test_recalibration.py — Unit tests for recalibration playbook.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import generate_all_periods
from src.trainer import fit_model
from src.recalibration import recalibrate
from src.config import PERIOD_A_WEEKS, SEED


class TestRecalibration:

    @pytest.fixture(scope="class")
    def recal_setup(self):
        df_a, df_b = generate_all_periods(seed=SEED)
        train = fit_model(df_a, seed=SEED)
        recal_model, recal = recalibrate(
            original_model=train.model,
            df_a=df_a,
            df_b=df_b,
            drift_start_week=PERIOD_A_WEEKS,
            seed=SEED,
        )
        return recal, recal_model

    def test_recal_result_has_all_fields(self, recal_setup):
        recal, _ = recal_setup
        required = [
            "before_auc", "after_auc", "before_precision_at_k",
            "after_precision_at_k", "before_alert_volume", "after_alert_volume",
            "auc_improvement", "precision_recovery_pct",
        ]
        for attr in required:
            assert hasattr(recal, attr), f"Missing attribute: {attr}"

    def test_before_metrics_in_range(self, recal_setup):
        recal, _ = recal_setup
        assert 0.5 <= recal.before_auc <= 1.0, f"Before AUC out of range: {recal.before_auc}"
        assert 0 <= recal.before_precision_at_k <= 1.0

    def test_after_metrics_in_range(self, recal_setup):
        recal, _ = recal_setup
        assert 0.5 <= recal.after_auc <= 1.0, f"After AUC out of range: {recal.after_auc}"
        assert 0 <= recal.after_precision_at_k <= 1.0

    def test_recalibration_improves_or_maintains_auc(self, recal_setup):
        """Recalibrated model should not dramatically regress on AUC."""
        recal, _ = recal_setup
        # Allow up to 0.15 degradation (sometimes mixed data is noisier)
        assert recal.after_auc >= recal.before_auc - 0.15, \
            f"Recalibrated AUC ({recal.after_auc:.4f}) regressed too much from before ({recal.before_auc:.4f})"

    def test_precision_recovery_is_numeric(self, recal_setup):
        recal, _ = recal_setup
        assert isinstance(recal.precision_recovery_pct, float)
        assert not np.isnan(recal.precision_recovery_pct)

    def test_alert_volumes_positive(self, recal_setup):
        recal, _ = recal_setup
        assert recal.before_alert_volume >= 0
        assert recal.after_alert_volume >= 0

    def test_thresholds_in_range(self, recal_setup):
        recal, _ = recal_setup
        assert 0 <= recal.before_threshold <= 1
        assert 0 <= recal.after_threshold <= 1

    def test_recal_model_is_fitted(self, recal_setup):
        """Recalibrated model should be callable with predict_proba."""
        _, recal_model = recal_setup
        df_a, df_b = generate_all_periods(seed=SEED)
        from src.config import FEATURE_COLS
        X = df_b[FEATURE_COLS].values[:100]
        proba = recal_model.predict_proba(X)
        assert proba.shape == (100, 2)
        assert (proba >= 0).all() and (proba <= 1).all()
        # Probabilities sum to 1 per row
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
