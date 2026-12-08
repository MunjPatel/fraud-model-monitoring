"""
Shared Plot Theme — dashboard / report quality figures.
Consistent Jerry.ai-style dark-ish growth analytics aesthetic.
(Mirrored from data-scientist/06_ds_experiment_lab/app/plot_theme.py)
"""

from __future__ import annotations
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Palette ────────────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#4A90D9",   # blue — baseline / normal
    "secondary": "#7BC67A",   # green — recalibrated / improved
    "danger":    "#E05C5C",   # red — drift / degradation
    "neutral":   "#9B9B9B",   # grey — reference
    "warning":   "#F5A623",   # orange — warnings
    "bg":        "#FAFAFA",   # near-white background
    "grid":      "#EBEBEB",   # grid lines
}

PERIOD_A_COLOR = COLORS["primary"]
PERIOD_B_COLOR = COLORS["danger"]
RECAL_COLOR    = COLORS["secondary"]
WARN_COLOR     = COLORS["warning"]
ALERT_COLOR    = COLORS["danger"]


def apply_theme(ax: matplotlib.axes.Axes | None = None) -> None:
    """Apply consistent styling to current or given axes."""
    if ax is None:
        ax = plt.gca()
    ax.set_facecolor(COLORS["bg"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["bottom"].set_color(COLORS["grid"])
    ax.tick_params(colors="#555555", labelsize=9)
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")


def new_fig(nrows: int = 1, ncols: int = 1, **kwargs) -> tuple:
    """Create a figure with the shared theme applied."""
    fig, axes = plt.subplots(nrows, ncols, **kwargs)
    fig.patch.set_facecolor("white")
    ax_list = np.array(axes).flatten() if nrows * ncols > 1 else [axes]
    for ax in ax_list:
        apply_theme(ax)
    return fig, axes


def save_fig(fig: matplotlib.figure.Figure, path: str, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → saved: {path}")
