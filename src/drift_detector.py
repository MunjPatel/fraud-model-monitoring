"""
drift_detector.py — Drift detection & incident management.

Scans the monitoring time-series and fires incidents when drift thresholds
are crossed. Implements JPMorgan-style three-tier alerting:

  Tier 1 (Watch)   — PSI 0.10–0.20 on any feature; KS p < 0.10
  Tier 2 (Warning) — PSI > 0.20 on any feature OR score PSI > 0.20
  Tier 3 (Incident)— Model degraded (precision@k -20%) OR alert volume +50%

Consecutive-window confirmation: Tier 3 fires on 2 consecutive Tier 2 weeks.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from typing import Optional
import pandas as pd

from src.config import PSI_WARN, PSI_ALERT, KS_ALPHA, PRECISION_DECAY_THRESHOLD


@dataclass
class DriftAlert:
    tier: int                   # 1, 2, or 3
    week: int
    period: str
    trigger: str                # human-readable trigger description
    score_psi: float
    max_feature_psi: float
    ks_pval: float
    precision_at_k: float
    baseline_precision_at_k: float
    alert_volume: float
    baseline_alert_volume: float
    precision_decay_pct: float
    alert_volume_spike_pct: float


@dataclass
class DriftIncident:
    fired: bool
    fire_week: Optional[int]
    fire_period: Optional[str]
    tier_3_trigger: str
    alerts: list[DriftAlert] = field(default_factory=list)
    recommendation: str = ""
    summary: str = ""


def detect_drift(monitoring_df: pd.DataFrame) -> DriftIncident:
    """
    Scan monitoring rows in week order, fire incident on first Tier 3 event.
    Returns DriftIncident with full alert history.
    """
    alerts: list[DriftAlert] = []
    consecutive_tier2 = 0
    incident_fired = False
    fire_week = None
    fire_period = None
    tier3_trigger = "none"

    # Find max feature PSI columns
    feat_psi_cols = [c for c in monitoring_df.columns if c.startswith("psi_")]

    for _, row in monitoring_df.sort_values("week").iterrows():
        max_feat_psi = max(row[feat_psi_cols]) if feat_psi_cols else 0.0
        s_psi = row["score_psi"]
        ks_pval = row["ks_pval"]
        pak = row["precision_at_k"]
        bpak = row["baseline_precision_at_k"]
        av = row["alert_volume"]
        bav = row["baseline_alert_volume"]

        prec_decay_pct = ((bpak - pak) / max(bpak, 1e-9)) if bpak > 0 else 0.0
        av_spike_pct = ((av - bav) / max(bav, 1e-9)) if bav > 0 else 0.0

        # Determine tier
        tier = 0
        trigger_parts = []

        # Tier 1: mild drift signals
        if PSI_WARN <= max_feat_psi < PSI_ALERT:
            tier = max(tier, 1)
            trigger_parts.append(f"feature PSI {max_feat_psi:.3f} (watch)")
        if ks_pval < 0.10:
            tier = max(tier, 1)
            trigger_parts.append(f"KS p={ks_pval:.4f} (watch)")

        # Tier 2: significant drift
        if max_feat_psi >= PSI_ALERT:
            tier = max(tier, 2)
            trigger_parts.append(f"feature PSI {max_feat_psi:.3f} ≥ 0.20 (warning)")
        if s_psi >= PSI_ALERT:
            tier = max(tier, 2)
            trigger_parts.append(f"score PSI {s_psi:.3f} ≥ 0.20 (warning)")
        if ks_pval < KS_ALPHA:
            tier = max(tier, 2)
            trigger_parts.append(f"KS p={ks_pval:.4f} < 0.05 (warning)")

        # Tier 3: model degradation
        if prec_decay_pct >= PRECISION_DECAY_THRESHOLD:
            tier = max(tier, 3)
            trigger_parts.append(
                f"precision@k decay {prec_decay_pct*100:.1f}% ≥ 20% (incident)"
            )
        if av_spike_pct >= 0.50:
            tier = max(tier, 3)
            trigger_parts.append(
                f"alert volume +{av_spike_pct*100:.0f}% ≥ 50% (incident)"
            )

        # Consecutive Tier 2 → auto-escalate
        if tier >= 2:
            consecutive_tier2 += 1
        else:
            consecutive_tier2 = 0

        if consecutive_tier2 >= 2 and tier == 2:
            tier = 3
            trigger_parts.append("2 consecutive Tier-2 weeks → auto-escalate")

        if tier > 0:
            alert = DriftAlert(
                tier=tier,
                week=int(row["week"]),
                period=str(row["period"]),
                trigger="; ".join(trigger_parts),
                score_psi=float(s_psi),
                max_feature_psi=float(max_feat_psi),
                ks_pval=float(ks_pval),
                precision_at_k=float(pak),
                baseline_precision_at_k=float(bpak),
                alert_volume=float(av),
                baseline_alert_volume=float(bav),
                precision_decay_pct=float(prec_decay_pct),
                alert_volume_spike_pct=float(av_spike_pct),
            )
            alerts.append(alert)

            if tier == 3 and not incident_fired:
                incident_fired = True
                fire_week = int(row["week"])
                fire_period = str(row["period"])
                tier3_trigger = "; ".join(trigger_parts)

    # Build recommendation
    if incident_fired:
        rec = (
            "TIER 3 INCIDENT — Immediate action required.\n"
            "1. Freeze live threshold at current level (do NOT raise).\n"
            "2. Pull held-out labeled data from drift window for rapid annotation.\n"
            "3. Retrain on mixed Period-A + drift-window data (see recalibration.py).\n"
            "4. Shadow-deploy recalibrated model; compare precision@5% on 1-week holdout.\n"
            "5. Gate production flip on: AUC ≥ baseline − 0.02 AND precision@5% ≥ baseline − 10%.\n"
            "6. File incident ticket; notify model risk & compliance within 24 h."
        )
        summary = (
            f"Drift incident fired at week {fire_week} (Period {fire_period}). "
            f"Trigger: {tier3_trigger}. "
            f"{len(alerts)} total alerts ({sum(1 for a in alerts if a.tier==3)} Tier-3, "
            f"{sum(1 for a in alerts if a.tier==2)} Tier-2, "
            f"{sum(1 for a in alerts if a.tier==1)} Tier-1)."
        )
    else:
        rec = "No Tier-3 incident detected. Continue standard weekly monitoring."
        summary = f"{len(alerts)} minor alerts. No incident triggered."

    return DriftIncident(
        fired=incident_fired,
        fire_week=fire_week,
        fire_period=fire_period,
        tier_3_trigger=tier3_trigger,
        alerts=alerts,
        recommendation=rec,
        summary=summary,
    )


def incident_to_json(incident: DriftIncident, path: str) -> None:
    """Serialize incident to JSON file."""
    d = {
        "fired": incident.fired,
        "fire_week": incident.fire_week,
        "fire_period": incident.fire_period,
        "tier_3_trigger": incident.tier_3_trigger,
        "summary": incident.summary,
        "recommendation": incident.recommendation,
        "n_alerts": len(incident.alerts),
        "alerts": [asdict(a) for a in incident.alerts],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    print(f"  → Incident saved: {path}")
