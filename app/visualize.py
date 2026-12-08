"""
visualize.py — Static plot generation for the monitoring lab.

Plots produced:
  1. monitoring_overview.png  — 4-panel: PSI score, KS stat, precision@k, alert volume
  2. feature_psi_heatmap.png  — weekly PSI per feature (heatmap)
  3. score_distribution.png   — violin/KDE per period
  4. recalibration_before_after.png — before vs after precision@k & AUC
  5. drift_incident_timeline.png — alert tier timeline
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from typing import Any

from app.plot_theme import (
    COLORS, new_fig, save_fig, apply_theme,
    PERIOD_A_COLOR, PERIOD_B_COLOR, RECAL_COLOR, WARN_COLOR,
)
from src.drift_detector import DriftIncident
from src.recalibration import RecalibrationResult
from src.config import FEATURE_COLS, PSI_WARN, PSI_ALERT


def _period_colors(periods: pd.Series) -> list[str]:
    return [PERIOD_A_COLOR if p == "A" else PERIOD_B_COLOR for p in periods]


def plot_monitoring_overview(
    mon_df: pd.DataFrame,
    incident: DriftIncident,
    output_dir: str,
) -> None:
    fig, axes = new_fig(nrows=2, ncols=2, figsize=(14, 9))
    ax_psi, ax_ks, ax_pak, ax_av = axes.flat

    weeks = mon_df["week"].values
    colors = _period_colors(mon_df["period"])

    # ── Score PSI ────────────────────────────────────────────────────────
    ax_psi.bar(weeks, mon_df["score_psi"], color=colors, zorder=3, width=0.7)
    ax_psi.axhline(PSI_WARN, ls="--", color=WARN_COLOR, lw=1.4, label=f"PSI warn={PSI_WARN}")
    ax_psi.axhline(PSI_ALERT, ls="--", color=COLORS["danger"], lw=1.4, label=f"PSI alert={PSI_ALERT}")
    if incident.fire_week is not None:
        ax_psi.axvline(incident.fire_week, color=COLORS["danger"], lw=2, ls=":", label="Incident")
    ax_psi.set_title("Score PSI (vs Period-A reference)")
    ax_psi.set_xlabel("Week")
    ax_psi.set_ylabel("PSI")
    ax_psi.legend(fontsize=8)

    # ── KS Statistic ─────────────────────────────────────────────────────
    ax_ks.bar(weeks, mon_df["ks_stat"], color=colors, zorder=3, width=0.7)
    if incident.fire_week is not None:
        ax_ks.axvline(incident.fire_week, color=COLORS["danger"], lw=2, ls=":", label="Incident")
    ax_ks.set_title("KS Statistic on Score Distribution")
    ax_ks.set_xlabel("Week")
    ax_ks.set_ylabel("KS statistic")

    # ── Precision@k ──────────────────────────────────────────────────────
    ax_pak.plot(weeks, mon_df["precision_at_k"], marker="o", color=PERIOD_A_COLOR,
                lw=2, zorder=3, label="Precision@5%")
    ax_pak.axhline(mon_df["baseline_precision_at_k"].iloc[0], ls="--",
                   color=COLORS["neutral"], lw=1.4, label="Baseline")
    decay_line = mon_df["baseline_precision_at_k"].iloc[0] * 0.80
    ax_pak.axhline(decay_line, ls=":", color=COLORS["danger"], lw=1.2, label="-20% threshold")
    ax_pak.fill_between(
        weeks,
        mon_df["precision_at_k"],
        alpha=0.15,
        color=[PERIOD_A_COLOR if p == "A" else PERIOD_B_COLOR for p in mon_df["period"]],
    )
    if incident.fire_week is not None:
        ax_pak.axvline(incident.fire_week, color=COLORS["danger"], lw=2, ls=":", label="Incident")
    ax_pak.set_title("Precision@5% Decay Over Time")
    ax_pak.set_xlabel("Week")
    ax_pak.set_ylabel("Precision@5%")
    ax_pak.legend(fontsize=8)

    # ── Alert Volume ─────────────────────────────────────────────────────
    ax_av.plot(weeks, mon_df["alert_volume"], marker="s", color=PERIOD_B_COLOR,
               lw=2, zorder=3, label="Alert volume/1k txns")
    ax_av.axhline(mon_df["baseline_alert_volume"].iloc[0], ls="--",
                  color=COLORS["neutral"], lw=1.4, label="Baseline volume")
    ax_av.axhline(mon_df["baseline_alert_volume"].iloc[0] * 1.5, ls=":",
                  color=COLORS["danger"], lw=1.2, label="+50% spike threshold")
    if incident.fire_week is not None:
        ax_av.axvline(incident.fire_week, color=COLORS["danger"], lw=2, ls=":", label="Incident")
    ax_av.set_title("Alert Volume (per 1 000 Transactions)")
    ax_av.set_xlabel("Week")
    ax_av.set_ylabel("Alerts / 1k txns")
    ax_av.legend(fontsize=8)

    # Period legend
    pa_patch = mpatches.Patch(color=PERIOD_A_COLOR, label="Period A (baseline)")
    pb_patch = mpatches.Patch(color=PERIOD_B_COLOR, label="Period B (drift)")
    fig.legend(handles=[pa_patch, pb_patch], loc="lower center", ncol=2,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Fraud Model Monitoring Overview — JPMorgan Surveillance Style",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "monitoring_overview.png"))


def plot_feature_psi_heatmap(
    mon_df: pd.DataFrame,
    output_dir: str,
) -> None:
    psi_cols = [c for c in mon_df.columns if c.startswith("psi_")]
    feat_labels = [c.replace("psi_", "") for c in psi_cols]
    psi_matrix = mon_df[psi_cols].values.T  # shape: (n_features, n_weeks)

    # Custom colormap: green → yellow → red
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "psi_cmap",
        [(0.0, "#7BC67A"), (PSI_WARN / 0.5, "#F5A623"), (PSI_ALERT / 0.5, "#E05C5C"), (1.0, "#8B0000")],
    )

    fig, ax = new_fig(figsize=(16, 5))
    im = ax.imshow(psi_matrix, aspect="auto", cmap=cmap, vmin=0, vmax=0.5,
                   interpolation="nearest")
    ax.set_yticks(range(len(feat_labels)))
    ax.set_yticklabels(feat_labels, fontsize=9)
    ax.set_xticks(range(len(mon_df)))
    ax.set_xticklabels(mon_df["week"].values, fontsize=7, rotation=45)
    ax.set_xlabel("Week")
    ax.set_title("Feature PSI Heatmap — Green=Stable, Yellow=Monitor, Red=Drift")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.01)
    cbar.set_label("PSI", fontsize=9)
    cbar.ax.axhline(PSI_WARN, color="orange", lw=1.5, ls="--")
    cbar.ax.axhline(PSI_ALERT, color="red", lw=1.5, ls="--")

    # Vertical line at period boundary
    n_a = (mon_df["period"] == "A").sum()
    ax.axvline(n_a - 0.5, color="black", lw=2, ls="--", label="Period B starts")
    ax.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "feature_psi_heatmap.png"))


def plot_score_distribution(
    model: Any,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    output_dir: str,
) -> None:
    from src.config import FEATURE_COLS, LABEL_COL

    scores_a = model.predict_proba(df_a[FEATURE_COLS].values)[:, 1]
    scores_b = model.predict_proba(df_b[FEATURE_COLS].values)[:, 1]

    fig, axes = new_fig(nrows=1, ncols=2, figsize=(13, 5))
    ax_kde, ax_box = axes

    # KDE
    from scipy.stats import gaussian_kde
    xs = np.linspace(0, 1, 300)
    kde_a = gaussian_kde(scores_a, bw_method=0.1)
    kde_b = gaussian_kde(scores_b, bw_method=0.1)
    ax_kde.fill_between(xs, kde_a(xs), alpha=0.4, color=PERIOD_A_COLOR, label="Period A")
    ax_kde.fill_between(xs, kde_b(xs), alpha=0.4, color=PERIOD_B_COLOR, label="Period B (drift)")
    ax_kde.plot(xs, kde_a(xs), color=PERIOD_A_COLOR, lw=2)
    ax_kde.plot(xs, kde_b(xs), color=PERIOD_B_COLOR, lw=2)
    ax_kde.set_title("Score Distribution: Period A vs B")
    ax_kde.set_xlabel("Fraud Score")
    ax_kde.set_ylabel("Density")
    ax_kde.legend(fontsize=9)

    # Box by label
    labels = ["Period A — Legit", "Period A — Fraud", "Period B — Legit", "Period B — Fraud"]
    data_parts = [
        scores_a[df_a[LABEL_COL].values == 0],
        scores_a[df_a[LABEL_COL].values == 1],
        scores_b[df_b[LABEL_COL].values == 0],
        scores_b[df_b[LABEL_COL].values == 1],
    ]
    bp_colors = [PERIOD_A_COLOR, PERIOD_A_COLOR, PERIOD_B_COLOR, PERIOD_B_COLOR]
    bp = ax_box.boxplot(data_parts, patch_artist=True, notch=False, widths=0.6)
    for patch, color in zip(bp["boxes"], bp_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax_box.set_xticklabels(labels, fontsize=8, rotation=20)
    ax_box.set_title("Score by Period × Label — Drift Closes Separation Gap")
    ax_box.set_ylabel("Fraud Score")

    fig.suptitle("Fraud Score Distribution Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "score_distribution.png"))


def plot_recalibration(
    recal: RecalibrationResult,
    output_dir: str,
) -> None:
    fig, axes = new_fig(nrows=1, ncols=2, figsize=(11, 5))
    ax_pak, ax_auc = axes

    metrics = ["Precision@5%", "Avg Precision (AP)"]
    before_vals = [recal.before_precision_at_k, recal.before_ap]
    after_vals  = [recal.after_precision_at_k,  recal.after_ap]

    x = np.arange(len(metrics))
    w = 0.35
    bars_b = ax_pak.bar(x - w/2, before_vals, w, label="Before recalibration",
                         color=PERIOD_B_COLOR, alpha=0.85, zorder=3)
    bars_a = ax_pak.bar(x + w/2, after_vals,  w, label="After recalibration",
                         color=RECAL_COLOR, alpha=0.85, zorder=3)
    ax_pak.set_xticks(x)
    ax_pak.set_xticklabels(metrics)
    ax_pak.set_ylabel("Score")
    ax_pak.set_title("Recalibration: Precision Recovery")
    ax_pak.legend(fontsize=9)

    # Add value labels
    for bar in bars_b:
        ax_pak.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars_a:
        ax_pak.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    # AUC comparison
    auc_metrics = ["AUC"]
    auc_before = [recal.before_auc]
    auc_after  = [recal.after_auc]
    xb = ax_auc.bar([0 - 0.2], auc_before, 0.35, color=PERIOD_B_COLOR, alpha=0.85,
                     label="Before", zorder=3)
    xa = ax_auc.bar([0 + 0.2], auc_after,  0.35, color=RECAL_COLOR,    alpha=0.85,
                     label="After",  zorder=3)
    ax_auc.set_xticks([0])
    ax_auc.set_xticklabels(auc_metrics)
    ax_auc.set_ylabel("AUC")
    ax_auc.set_ylim(max(0, min(auc_before + auc_after) - 0.05), 1.0)
    ax_auc.set_title(f"AUC Comparison (Δ={recal.auc_improvement:+.4f})")
    ax_auc.legend(fontsize=9)
    for bar in [xb[0], xa[0]]:
        ax_auc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)

    recovery_pct = recal.precision_recovery_pct * 100
    fig.suptitle(
        f"Model Recalibration — Precision@5% Recovery: {recovery_pct:+.1f}%",
        fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "recalibration_before_after.png"))


def plot_drift_incident_timeline(
    incident: DriftIncident,
    output_dir: str,
) -> None:
    if not incident.alerts:
        print("  → No alerts to plot for incident timeline.")
        return

    alerts = incident.alerts
    weeks = [a.week for a in alerts]
    tiers = [a.tier for a in alerts]

    tier_colors = {1: WARN_COLOR, 2: "#F5A623", 3: COLORS["danger"]}
    tier_labels = {1: "Tier 1 — Watch", 2: "Tier 2 — Warning", 3: "Tier 3 — Incident"}

    fig, ax = new_fig(figsize=(13, 4))

    for t, color, label in [(1, tier_colors[1], tier_labels[1]),
                             (2, tier_colors[2], tier_labels[2]),
                             (3, tier_colors[3], tier_labels[3])]:
        w = [weeks[i] for i in range(len(alerts)) if tiers[i] == t]
        v = [t for _ in w]
        ax.scatter(w, v, color=color, s=120, zorder=4, label=label)

    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["Tier 1\nWatch", "Tier 2\nWarning", "Tier 3\nIncident"])
    ax.set_xlabel("Week")
    ax.set_title("Drift Alert Timeline")
    ax.legend(fontsize=9, loc="upper left")

    if incident.fire_week is not None:
        ax.axvline(incident.fire_week, color=COLORS["danger"], lw=2, ls="--",
                   label=f"Incident fired (week {incident.fire_week})")
        ax.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    save_fig(fig, os.path.join(output_dir, "drift_incident_timeline.png"))


def generate_all_plots(
    model: Any,
    mon_df: pd.DataFrame,
    incident: DriftIncident,
    recal: RecalibrationResult,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    output_dir: str,
) -> None:
    print("\n[Plots] Generating monitoring visualizations...")
    matplotlib.use("Agg")

    plot_monitoring_overview(mon_df, incident, output_dir)
    plot_feature_psi_heatmap(mon_df, output_dir)
    plot_score_distribution(model, df_a, df_b, output_dir)
    plot_recalibration(recal, output_dir)
    plot_drift_incident_timeline(incident, output_dir)
    print("  → All plots saved.")
