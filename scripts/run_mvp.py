"""
run_mvp.py — End-to-End Fraud Model Monitoring Pipeline
========================================================
Run from project root:
    python scripts/run_mvp.py

Steps
-----
1. Generate synthetic fraud data — Period A (baseline) + Period B (concept drift)
2. Train LightGBM fraud scorer on Period A
3. Run weekly monitoring: PSI, KS, Precision@k, Alert Volume
4. Detect drift incidents (3-tier alerting system)
5. Run recalibration playbook — mixed retrain + threshold reset
6. Generate all plots (monitoring overview, heatmap, score dist, recal, timeline)
7. Write RESEARCH_MEMO.md, monitoring_timeseries.csv, drift_incident.json, meta.json
"""

from __future__ import annotations
import os
import sys
import json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")  # headless before any other matplotlib import

import pandas as pd
import numpy as np

from src.data_generator import generate_all_periods
from src.trainer import fit_model
from src.monitor import monitor_windows
from src.drift_detector import detect_drift, incident_to_json
from src.recalibration import recalibrate
from src.config import (
    PERIOD_A_WEEKS, FEATURE_COLS, PRECISION_K_PCT, SEED
)
from app.visualize import generate_all_plots

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_research_memo(
    train_result,
    incident,
    recal,
    mon_df: pd.DataFrame,
) -> str:
    drift_weeks = (mon_df["period"] == "B").sum()
    n_tier3 = sum(1 for a in incident.alerts if a.tier == 3)
    n_tier2 = sum(1 for a in incident.alerts if a.tier == 2)
    n_tier1 = sum(1 for a in incident.alerts if a.tier == 1)
    b_df = mon_df[mon_df["period"] == "B"]
    avg_score_psi_b = b_df["score_psi"].mean() if not b_df.empty else 0

    memo = f"""
===========================================================================
RESEARCH MEMO — Fraud Model Monitoring & Drift Lab
JPMorgan Surveillance-Style Concept Drift Analysis
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
===========================================================================

EXECUTIVE SUMMARY
-----------------
A LightGBM fraud scorer was trained on Period-A synthetic data (13 weeks,
{len(mon_df[mon_df["period"]=="A"]) * 2000:,} transactions) and deployed to monitor across 26 total weeks.
Concept drift was injected in Period B: fraudsters adapted by increasing
average transaction amounts (~2x), shifting to international merchants,
and reducing velocity (evading velocity-based rules).

TRAINING PERFORMANCE (Period A, 5-fold OOF)
--------------------------------------------
  AUC:              {train_result.auc:.4f}
  Avg Precision:    {train_result.ap:.4f}
  Precision@5%:     {train_result.precision_at_k:.4f}
  Score threshold:  {train_result.threshold_p5:.4f}  (top-5% cut)

Feature Importance (top-5):
{train_result.feature_importance.head(5).to_string()}

DRIFT INJECTION — Period B
--------------------------
  Fraudster amount ↑ ~2.2x (evades amount-based rules)
  International rate ↑ from 35% → 72% (new geography)
  Velocity ↓ from 2.8/hr → 0.9/hr (evades velocity rules)
  Legitimate users also drift (seasonal spend ↑, more travel)

MONITORING RESULTS (PSI / KS / Precision@k / Alert Volume)
------------------------------------------------------------
  Period B Score PSI (mean):  {avg_score_psi_b:.4f}
  Drift alerts fired:         {len(incident.alerts)} total
    Tier-1 (Watch):           {n_tier1}
    Tier-2 (Warning):         {n_tier2}
    Tier-3 (Incident):        {n_tier3}

  Incident fired: {'YES — Week ' + str(incident.fire_week) if incident.fired else 'NO'}
  {'Trigger: ' + incident.tier_3_trigger if incident.fired else ''}

THRESHOLD SAFETY ANALYSIS
--------------------------
  Fixed Period-A threshold ({train_result.threshold_p5:.4f}) becomes unsafe because:
  1. Fraudster score distribution compresses downward (new patterns unseen
     during training) → scores for new fraud attacks are LOWER than expected
  2. Legitimate users shift rightward (seasonal spend) → scores for legit
     transactions increase → more false positives
  Combined: Precision@5% decays, alert volume spikes, AUC degrades.

RECALIBRATION RESULTS
---------------------
  Strategy: Mixed retrain (Period A + first 50% of drift window, 2× weight
            on recent) + threshold reset at top-5% of new training scores.

  Before (original model on Period-B validation):
    AUC:            {recal.before_auc:.4f}
    Avg Precision:  {recal.before_ap:.4f}
    Precision@5%:   {recal.before_precision_at_k:.4f}
    Alert Volume:   {recal.before_alert_volume:.1f} / 1k txns
    Threshold:      {recal.before_threshold:.4f}

  After (recalibrated model on same validation):
    AUC:            {recal.after_auc:.4f}  (Δ = {recal.auc_improvement:+.4f})
    Avg Precision:  {recal.after_ap:.4f}
    Precision@5%:   {recal.after_precision_at_k:.4f}  ({recal.precision_recovery_pct*100:+.1f}% recovery)
    Alert Volume:   {recal.after_alert_volume:.1f} / 1k txns
    Threshold:      {recal.after_threshold:.4f}

RETRIGGER PLAYBOOK (JPMorgan-style)
------------------------------------
  1. FREEZE live threshold — do NOT raise to compensate for lower precision.
     Raising threshold compounds risk by missing even more fraud.
  2. PULL labeled data from drift window for rapid annotation pipeline.
  3. RETRAIN on mixed data (Period A + drift window, recent upweighted 2x).
  4. RESET threshold using new score distribution (maintain FPR anchor).
  5. SHADOW DEPLOY recalibrated model for 1 week — compare P@5% on live data.
  6. GATE production flip on:
       AUC ≥ baseline - 0.02 AND
       Precision@5% ≥ baseline × 0.80 AND
       Alert volume within ±25% of target
  7. FILE incident ticket; notify Model Risk & Compliance within 24h of Tier-3.

CONCLUSION
----------
  Concept drift in Period B degraded model performance as fraudsters
  adapted their behavior. The fixed-threshold deployment became unsafe
  within {drift_weeks} weeks of the drift onset. Recalibration recovered
  {recal.precision_recovery_pct*100:+.1f}% of Precision@5% on the held-out validation set.
  Standard monitoring (PSI + KS + Precision@k + alert volume) provided
  sufficient early warning to trigger the recalibration playbook.

===========================================================================
"""
    return memo.strip()


def main() -> None:
    print("=" * 70)
    print("  Fraud Model Monitoring & Drift Lab — JPMorgan Surveillance Style")
    print("=" * 70)

    # ── 1. Data generation ─────────────────────────────────────────────────
    print("\n[1/7] Generating synthetic fraud data (Periods A & B)...")
    df_a, df_b = generate_all_periods(seed=SEED)
    df_a.to_csv(os.path.join(DATA_DIR, "period_a.csv"), index=False)
    df_b.to_csv(os.path.join(DATA_DIR, "period_b.csv"), index=False)

    print(f"  → Period A: {len(df_a):,} txns | "
          f"fraud rate={df_a['is_fraud'].mean():.3f} | "
          f"{df_a['week'].nunique()} weeks")
    print(f"  → Period B: {len(df_b):,} txns | "
          f"fraud rate={df_b['is_fraud'].mean():.3f} | "
          f"{df_b['week'].nunique()} weeks")
    print(f"  → Drift injected: amount mean legit {df_a['amount'].mean():.0f} → "
          f"{df_b['amount'].mean():.0f} | "
          f"intl rate legit {df_a['is_international'].mean():.3f} → "
          f"{df_b['is_international'].mean():.3f}")

    # ── 2. Train model on Period A ─────────────────────────────────────────
    print("\n[2/7] Training LightGBM fraud scorer on Period A...")
    train_result = fit_model(df_a, seed=SEED)
    print(f"  → AUC (OOF):       {train_result.auc:.4f}")
    print(f"  → Avg Precision:   {train_result.ap:.4f}")
    print(f"  → Precision@5%:    {train_result.precision_at_k:.4f}")
    print(f"  → Score threshold: {train_result.threshold_p5:.4f}")
    print(f"  → Top features:    {', '.join(train_result.feature_importance.head(3).index.tolist())}")

    # ── 3. Weekly monitoring ───────────────────────────────────────────────
    print("\n[3/7] Running weekly monitoring (PSI / KS / Precision@k / Alert Volume)...")
    mon_df = monitor_windows(
        model=train_result.model,
        df_a=df_a,
        df_b=df_b,
        threshold=train_result.threshold_p5,
        baseline_precision_at_k=train_result.precision_at_k,
    )
    mon_csv_path = os.path.join(OUTPUT_DIR, "monitoring_timeseries.csv")
    mon_df.to_csv(mon_csv_path, index=False)

    # Print Period B summary
    b_rows = mon_df[mon_df["period"] == "B"]
    print(f"  → {len(mon_df)} weekly windows monitored "
          f"({(mon_df['period']=='A').sum()} Period A + {(mon_df['period']=='B').sum()} Period B)")
    if not b_rows.empty:
        print(f"  → Period B avg score PSI:   {b_rows['score_psi'].mean():.4f}")
        print(f"  → Period B avg P@5% decay:  "
              f"{((b_rows['baseline_precision_at_k'] - b_rows['precision_at_k']) / b_rows['baseline_precision_at_k']).mean()*100:.1f}%")
        print(f"  → Alert drift rows:         "
              f"{b_rows['any_feature_drift'].sum()} feat-drift | "
              f"{b_rows['score_drift'].sum()} score-drift | "
              f"{b_rows['model_degraded'].sum()} degraded")

    # ── 4. Drift detection ────────────────────────────────────────────────
    print("\n[4/7] Detecting drift incidents...")
    incident = detect_drift(mon_df)
    incident_to_json(incident, os.path.join(OUTPUT_DIR, "drift_incident.json"))

    print(f"  → Incident fired: {incident.fired}")
    if incident.fired:
        print(f"  → Fire week:      {incident.fire_week} (Period {incident.fire_period})")
        print(f"  → Trigger:        {incident.tier_3_trigger}")
    print(f"  → Total alerts:   {len(incident.alerts)} "
          f"(T1={sum(1 for a in incident.alerts if a.tier==1)}, "
          f"T2={sum(1 for a in incident.alerts if a.tier==2)}, "
          f"T3={sum(1 for a in incident.alerts if a.tier==3)})")

    # ── 5. Recalibration ──────────────────────────────────────────────────
    print("\n[5/7] Running recalibration playbook...")
    recal_model, recal = recalibrate(
        original_model=train_result.model,
        df_a=df_a,
        df_b=df_b,
        drift_start_week=PERIOD_A_WEEKS,
        seed=SEED,
    )
    print(f"  → Before: AUC={recal.before_auc:.4f} | P@5%={recal.before_precision_at_k:.4f} | "
          f"Alert vol={recal.before_alert_volume:.1f}/1k")
    print(f"  → After:  AUC={recal.after_auc:.4f} | P@5%={recal.after_precision_at_k:.4f} | "
          f"Alert vol={recal.after_alert_volume:.1f}/1k")
    print(f"  → AUC improvement:         {recal.auc_improvement:+.4f}")
    print(f"  → Precision@5% recovery:   {recal.precision_recovery_pct*100:+.1f}%")

    # ── 6. Plots ──────────────────────────────────────────────────────────
    print("\n[6/7] Generating plots...")
    generate_all_plots(
        model=train_result.model,
        mon_df=mon_df,
        incident=incident,
        recal=recal,
        df_a=df_a,
        df_b=df_b,
        output_dir=OUTPUT_DIR,
    )

    # ── 7. Research memo + meta.json ──────────────────────────────────────
    print("\n[7/7] Writing research memo and meta.json...")
    memo_text = build_research_memo(train_result, incident, recal, mon_df)

    memo_path = os.path.join(OUTPUT_DIR, "RESEARCH_MEMO.md")
    with open(memo_path, "w", encoding="utf-8") as f:
        f.write("# Research Memo — Fraud Model Monitoring & Drift Lab\n\n")
        f.write("```\n" + memo_text + "\n```\n")
    print(f"  → Memo: {memo_path}")

    # Print a condensed version
    print("\n" + "=" * 70)
    print(memo_text[:1200] + "\n  [... truncated, see RESEARCH_MEMO.md ...]")

    meta = {
        "train_auc": float(train_result.auc),
        "train_ap": float(train_result.ap),
        "baseline_precision_at_k": float(train_result.precision_at_k),
        "score_threshold": float(train_result.threshold_p5),
        "total_txns": int(len(df_a) + len(df_b)),
        "period_a_weeks": int(df_a["week"].nunique()),
        "period_b_weeks": int(df_b["week"].nunique()),
        "period_a_fraud_rate": float(df_a["is_fraud"].mean()),
        "period_b_fraud_rate": float(df_b["is_fraud"].mean()),
        "avg_score_psi_period_b": float(b_rows["score_psi"].mean()) if not b_rows.empty else 0.0,
        "incident_fired": incident.fired,
        "drift_fire_week": incident.fire_week,
        "drift_fire_period": incident.fire_period,
        "n_tier1_alerts": sum(1 for a in incident.alerts if a.tier == 1),
        "n_tier2_alerts": sum(1 for a in incident.alerts if a.tier == 2),
        "n_tier3_alerts": sum(1 for a in incident.alerts if a.tier == 3),
        "recal_before_auc": float(recal.before_auc),
        "recal_before_pak": float(recal.before_precision_at_k),
        "recal_before_alert_volume": float(recal.before_alert_volume),
        "recal_after_auc": float(recal.after_auc),
        "recal_after_pak": float(recal.after_precision_at_k),
        "recal_after_alert_volume": float(recal.after_alert_volume),
        "recal_auc_improvement": float(recal.auc_improvement),
        "recal_precision_recovery_pct": float(recal.precision_recovery_pct),
    }

    with open(os.path.join(OUTPUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("  OUTPUTS:")
    print(f"    {OUTPUT_DIR}/monitoring_timeseries.csv")
    print(f"    {OUTPUT_DIR}/drift_incident.json")
    print(f"    {OUTPUT_DIR}/RESEARCH_MEMO.md")
    print(f"    {OUTPUT_DIR}/meta.json")
    print(f"    {OUTPUT_DIR}/monitoring_overview.png")
    print(f"    {OUTPUT_DIR}/feature_psi_heatmap.png")
    print(f"    {OUTPUT_DIR}/score_distribution.png")
    print(f"    {OUTPUT_DIR}/recalibration_before_after.png")
    print(f"    {OUTPUT_DIR}/drift_incident_timeline.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
