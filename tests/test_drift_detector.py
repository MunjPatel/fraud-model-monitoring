"""
test_drift_detector.py — Unit tests for drift detection + incident firing.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.drift_detector import detect_drift, incident_to_json, DriftIncident
from src.config import PSI_ALERT, PSI_WARN


def _make_mon_row(
    week: int,
    period: str = "A",
    score_psi: float = 0.05,
    psi_amount_log: float = 0.05,
    psi_is_international: float = 0.05,
    ks_pval: float = 0.5,
    precision_at_k: float = 0.80,
    baseline_precision_at_k: float = 0.80,
    alert_volume: float = 50.0,
    baseline_alert_volume: float = 50.0,
) -> dict:
    return {
        "week": week,
        "period": period,
        "n_txns": 2000,
        "n_fraud": 50,
        "fraud_rate": 0.025,
        "psi_amount_log": psi_amount_log,
        "psi_hour_sin": 0.03,
        "psi_hour_cos": 0.03,
        "psi_days_since_last_tx": 0.04,
        "psi_merchant_risk": 0.04,
        "psi_velocity_1h": 0.05,
        "psi_card_age_days": 0.03,
        "psi_is_international": psi_is_international,
        "score_psi": score_psi,
        "ks_stat": 0.05,
        "ks_pval": ks_pval,
        "precision_at_k": precision_at_k,
        "alert_volume": alert_volume,
        "baseline_alert_volume": baseline_alert_volume,
        "baseline_precision_at_k": baseline_precision_at_k,
        "any_feature_drift": psi_amount_log >= PSI_ALERT or psi_is_international >= PSI_ALERT,
        "score_drift": score_psi >= PSI_ALERT,
        "model_degraded": (baseline_precision_at_k - precision_at_k) / max(baseline_precision_at_k, 1e-9) >= 0.20,
        "alert_spike": alert_volume >= baseline_alert_volume * 1.5,
    }


class TestDriftDetector:

    def test_no_drift_no_incident(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        rows += [_make_mon_row(w, period="B") for w in range(13, 26)]
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert not incident.fired
        assert incident.fire_week is None

    def test_tier3_fires_on_precision_decay(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        # Period B: big precision drop
        for w in range(13, 26):
            rows.append(_make_mon_row(
                w, period="B",
                precision_at_k=0.40,          # 50% drop from 0.80 baseline
                baseline_precision_at_k=0.80,
                score_psi=0.25,
                psi_is_international=0.30,
                ks_pval=0.001,
            ))
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert incident.fired, "Should have fired a Tier-3 incident"
        assert incident.fire_week is not None
        assert incident.fire_week >= 13, "Incident should fire in Period B"

    def test_tier3_fires_on_alert_spike(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        for w in range(13, 26):
            rows.append(_make_mon_row(
                w, period="B",
                alert_volume=100.0,
                baseline_alert_volume=50.0,    # 100% spike > 50% threshold
            ))
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert incident.fired, "Alert volume spike should fire Tier-3"

    def test_tier1_only_no_incident(self):
        """Watch-level alerts don't fire incident."""
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        for w in range(13, 26):
            rows.append(_make_mon_row(
                w, period="B",
                score_psi=0.12,
                ks_pval=0.08,
                psi_is_international=0.11,
            ))
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert not incident.fired
        # But should have tier-1 alerts
        assert any(a.tier == 1 for a in incident.alerts)

    def test_tier2_escalates_to_tier3_after_2_consecutive(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        # 3 consecutive Tier-2 weeks (but no Tier-3 triggers alone)
        for w in range(13, 26):
            rows.append(_make_mon_row(
                w, period="B",
                score_psi=0.25,          # Tier-2 (PSI > 0.20)
                psi_is_international=0.22,
                ks_pval=0.01,            # Tier-2 (p < 0.05)
                precision_at_k=0.72,     # 10% drop — not Tier-3 alone
                baseline_precision_at_k=0.80,
            ))
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        # After 2 consecutive Tier-2 → escalates to Tier-3
        assert incident.fired, "2 consecutive Tier-2 should escalate to Tier-3"

    def test_incident_summary_populated(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        for w in range(13, 26):
            rows.append(_make_mon_row(
                w, period="B",
                precision_at_k=0.40,
                baseline_precision_at_k=0.80,
            ))
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert incident.summary
        assert incident.recommendation

    def test_incident_to_json(self, tmp_path):
        rows = [_make_mon_row(w) for w in range(5)]
        rows += [
            _make_mon_row(w, period="B", precision_at_k=0.40, baseline_precision_at_k=0.80)
            for w in range(5, 10)
        ]
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        out_path = str(tmp_path / "incident.json")
        incident_to_json(incident, out_path)
        import json
        with open(out_path) as f:
            d = json.load(f)
        assert "fired" in d
        assert "alerts" in d
        assert isinstance(d["alerts"], list)

    def test_no_alerts_in_stable_period(self):
        rows = [_make_mon_row(w, period="A") for w in range(13)]
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        assert len(incident.alerts) == 0

    def test_all_alerts_have_valid_tier(self):
        rows = [_make_mon_row(w, period="A") for w in range(10)]
        rows += [
            _make_mon_row(w, period="B",
                          score_psi=0.3, ks_pval=0.001,
                          precision_at_k=0.40, baseline_precision_at_k=0.80)
            for w in range(10, 20)
        ]
        mon_df = pd.DataFrame(rows)
        incident = detect_drift(mon_df)
        for a in incident.alerts:
            assert a.tier in {1, 2, 3}, f"Invalid tier: {a.tier}"
