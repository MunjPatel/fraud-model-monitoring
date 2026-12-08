"""
dashboard.py — Streamlit dashboard for Fraud Model Monitoring Lab.

Run from project root:
    streamlit run app/dashboard.py

Tabs:
  1. Overview — monitoring time-series with drift alerts
  2. Feature Drift — PSI heatmap and feature-level breakdowns
  3. Score Distribution — Period A vs B KDE
  4. Recalibration — before/after metrics
  5. Incident Log — drift alerts table + recommendation
"""

from __future__ import annotations
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# Allow running from project root or app/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.plot_theme import (
    COLORS, new_fig, save_fig, apply_theme,
    PERIOD_A_COLOR, PERIOD_B_COLOR, RECAL_COLOR, WARN_COLOR,
)
from src.config import PSI_WARN, PSI_ALERT, PRECISION_K_PCT, FEATURE_COLS


# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Model Monitoring — JPMorgan Surveillance Style",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


@st.cache_data
def load_monitoring_data() -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, "monitoring_timeseries.csv")
    if not os.path.exists(path):
        st.error(f"Run `python scripts/run_mvp.py` first to generate outputs.")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_meta() -> dict:
    path = os.path.join(OUTPUT_DIR, "meta.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_incident() -> dict:
    path = os.path.join(OUTPUT_DIR, "drift_incident.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ── Load data ──────────────────────────────────────────────────────────────
mon_df = load_monitoring_data()
meta = load_meta()
incident = load_incident()

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Fraud Model Monitor")
st.sidebar.markdown("**JPMorgan-style Surveillance Dashboard**")
st.sidebar.markdown("---")

fired = incident.get("fired", False)
fire_week = incident.get("fire_week", None)

if fired:
    st.sidebar.error(f"🚨 INCIDENT FIRED — Week {fire_week}")
else:
    st.sidebar.success("✅ No active incident")

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Performance (Training)**")
if meta:
    st.sidebar.metric("AUC (Period A)", f"{meta.get('train_auc', 0):.4f}")
    st.sidebar.metric("Precision@5% (baseline)", f"{meta.get('baseline_precision_at_k', 0):.4f}")
    st.sidebar.metric("Total transactions", f"{meta.get('total_txns', 0):,}")
    st.sidebar.metric("Drift fired at week", meta.get("drift_fire_week", "N/A"))

st.sidebar.markdown("---")
st.sidebar.markdown("**PSI Thresholds**")
st.sidebar.caption(f"🟡 Warn: PSI > {PSI_WARN}")
st.sidebar.caption(f"🔴 Alert: PSI > {PSI_ALERT}")

# ── Tabs ───────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📈 Overview",
    "🧬 Feature Drift",
    "📊 Score Distribution",
    "🔄 Recalibration",
    "🚨 Incident Log",
])

# ══════════════════════════════════════════════════════════════════════════
# Tab 1 — Overview
# ══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("Monitoring Overview")
    st.caption(
        "Weekly monitoring metrics across Period A (baseline) and Period B (concept drift). "
        "Vertical dashed line marks when the Tier-3 incident fired."
    )

    overview_img = os.path.join(OUTPUT_DIR, "monitoring_overview.png")
    if os.path.exists(overview_img):
        st.image(overview_img, use_container_width=True)
    else:
        st.warning("Run `python scripts/run_mvp.py` to generate plots.")

    col1, col2, col3, col4 = st.columns(4)
    if not mon_df.empty:
        last_b = mon_df[mon_df["period"] == "B"].iloc[-1] if "B" in mon_df["period"].values else None
        last_a = mon_df[mon_df["period"] == "A"].iloc[-1] if "A" in mon_df["period"].values else None

        with col1:
            if last_b is not None:
                delta_pak = last_b["precision_at_k"] - last_b["baseline_precision_at_k"]
                st.metric(
                    "Latest Precision@5%",
                    f"{last_b['precision_at_k']:.4f}",
                    delta=f"{delta_pak:+.4f} vs baseline",
                    delta_color="inverse",
                )
        with col2:
            if last_b is not None:
                st.metric(
                    "Latest Score PSI",
                    f"{last_b['score_psi']:.4f}",
                    delta=f"Alert > {PSI_ALERT}",
                    delta_color="off",
                )
        with col3:
            if last_b is not None:
                st.metric("Latest KS p-value", f"{last_b['ks_pval']:.4f}")
        with col4:
            if last_b is not None:
                delta_av = last_b["alert_volume"] - last_b["baseline_alert_volume"]
                st.metric(
                    "Alert Volume / 1k",
                    f"{last_b['alert_volume']:.1f}",
                    delta=f"{delta_av:+.1f} vs baseline",
                    delta_color="inverse",
                )

    st.subheader("Full Monitoring Time-Series")
    st.dataframe(mon_df.round(4), use_container_width=True, height=300)


# ══════════════════════════════════════════════════════════════════════════
# Tab 2 — Feature Drift
# ══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("Feature-Level Drift (PSI)")
    st.caption(
        "PSI heatmap: green = stable (< 0.10), yellow = monitor (0.10–0.20), "
        "red = significant drift (> 0.20)."
    )

    heatmap_img = os.path.join(OUTPUT_DIR, "feature_psi_heatmap.png")
    if os.path.exists(heatmap_img):
        st.image(heatmap_img, use_container_width=True)

    st.subheader("Feature PSI by Week")
    psi_cols = [c for c in mon_df.columns if c.startswith("psi_")]

    if psi_cols:
        selected_feat = st.selectbox("Select feature", options=psi_cols,
                                     format_func=lambda c: c.replace("psi_", ""))
        fig, ax = new_fig(figsize=(12, 4))
        colors = [PERIOD_A_COLOR if p == "A" else PERIOD_B_COLOR for p in mon_df["period"]]
        ax.bar(mon_df["week"], mon_df[selected_feat], color=colors, zorder=3, width=0.7)
        ax.axhline(PSI_WARN, ls="--", color=WARN_COLOR, lw=1.4, label=f"Warn={PSI_WARN}")
        ax.axhline(PSI_ALERT, ls="--", color=COLORS["danger"], lw=1.4, label=f"Alert={PSI_ALERT}")
        ax.set_xlabel("Week")
        ax.set_ylabel("PSI")
        ax.set_title(f"PSI — {selected_feat.replace('psi_', '')}")
        ax.legend(fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    # Period B max PSI summary
    if "B" in mon_df["period"].values:
        df_b = mon_df[mon_df["period"] == "B"]
        psi_summary = {c.replace("psi_", ""): df_b[c].max() for c in psi_cols}
        psi_df = pd.DataFrame.from_dict(psi_summary, orient="index", columns=["max_psi_period_b"])
        psi_df["status"] = psi_df["max_psi_period_b"].apply(
            lambda x: "🔴 Drift" if x >= PSI_ALERT else ("🟡 Monitor" if x >= PSI_WARN else "🟢 Stable")
        )
        psi_df = psi_df.sort_values("max_psi_period_b", ascending=False)
        st.subheader("Period B Peak PSI by Feature")
        st.dataframe(psi_df.round(4), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# Tab 3 — Score Distribution
# ══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("Score Distribution Shift")
    dist_img = os.path.join(OUTPUT_DIR, "score_distribution.png")
    if os.path.exists(dist_img):
        st.image(dist_img, use_container_width=True)
    else:
        st.info("Run mvp to generate score distribution plots.")

    st.caption(
        "Period B shifts the score distribution rightward for legitimate users, "
        "while fraud scores compress — the model loses discriminative power."
    )


# ══════════════════════════════════════════════════════════════════════════
# Tab 4 — Recalibration
# ══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("Recalibration Playbook")
    st.markdown("""
**Strategy:** Mixed retrain (Period A + first 50% of Period B with 2× sample weight on recent) 
→ threshold reset at same FPR anchor → validate on held-out 50% of Period B.
    """)

    recal_img = os.path.join(OUTPUT_DIR, "recalibration_before_after.png")
    if os.path.exists(recal_img):
        st.image(recal_img, use_container_width=True)

    if meta:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Before → After AUC",
                      f"{meta.get('recal_after_auc', 0):.4f}",
                      delta=f"{meta.get('recal_auc_improvement', 0):+.4f}")
        with col2:
            st.metric("Before → After Precision@5%",
                      f"{meta.get('recal_after_pak', 0):.4f}",
                      delta=f"{meta.get('recal_precision_recovery_pct', 0)*100:+.1f}%")
        with col3:
            st.metric("Alert Volume Change",
                      f"{meta.get('recal_after_alert_volume', 0):.1f} / 1k",
                      delta=f"Before: {meta.get('recal_before_alert_volume', 0):.1f}")

    st.markdown("""
---
### Production Gate Criteria
| Metric | Requirement |
|---|---|
| AUC | ≥ baseline − 0.02 |
| Precision@5% | ≥ baseline × 0.80 |
| Alert volume | Within ±25% of baseline |
| Shadow window | 1 week before hard cutover |
    """)


# ══════════════════════════════════════════════════════════════════════════
# Tab 5 — Incident Log
# ══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("Drift Incident Log")

    timeline_img = os.path.join(OUTPUT_DIR, "drift_incident_timeline.png")
    if os.path.exists(timeline_img):
        st.image(timeline_img, use_container_width=True)

    if incident:
        if incident.get("fired"):
            st.error(f"🚨 **TIER 3 INCIDENT** fired at Week {incident['fire_week']} "
                     f"(Period {incident['fire_period']})")
            st.markdown(f"**Trigger:** {incident.get('tier_3_trigger', 'N/A')}")
            st.markdown(f"**Summary:** {incident.get('summary', 'N/A')}")
            st.subheader("Recommendation")
            st.code(incident.get("recommendation", ""), language="")
        else:
            st.success("✅ No Tier-3 incident detected.")
            st.info(incident.get("summary", ""))

        alerts = incident.get("alerts", [])
        if alerts:
            st.subheader(f"All Alerts ({len(alerts)} total)")
            alerts_df = pd.DataFrame(alerts)
            # Color-code tier
            def tier_label(t):
                return {1: "🟡 Watch", 2: "🟠 Warning", 3: "🔴 Incident"}.get(t, str(t))
            alerts_df["tier_label"] = alerts_df["tier"].apply(tier_label)
            display_cols = [
                "tier_label", "week", "period", "trigger",
                "score_psi", "max_feature_psi", "ks_pval",
                "precision_at_k", "precision_decay_pct", "alert_volume_spike_pct",
            ]
            st.dataframe(alerts_df[display_cols].round(4), use_container_width=True, height=400)
    else:
        st.info("Run `python scripts/run_mvp.py` first to generate incident data.")

    # Research memo
    memo_path = os.path.join(OUTPUT_DIR, "RESEARCH_MEMO.md")
    if os.path.exists(memo_path):
        st.subheader("Research Memo")
        with open(memo_path, encoding="utf-8") as f:
            st.markdown(f.read())
