"""
House style and figure builders.

All figures share one visual system so the report reads as a single document:

* a fixed categorical order (blue, orange, aqua, yellow, magenta, ...) that is
  assigned by series identity and never cycled;
* one single-hue blue ramp for every magnitude encoding (heatmaps, choropleths);
* a blue-to-red diverging ramp with a neutral grey midpoint, used only where the
  data has a true zero point (prediction bias, year-on-year change);
* recessive grey axes and hairline grids, so the data marks carry the contrast;
* no dual-axis plots anywhere - two measures on different scales are drawn as
  two panels instead.

The categorical order and ramp steps are a validated colour-blind-safe set;
charts whose marks are compared pairwise rather than in sequence (scatter,
choropleth) are capped at the first three slots, which clear the separation
floors for every pair.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

#: Categorical slots, assigned in this fixed order by series identity.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
#: Pairwise-compared forms (scatter, choropleth overlays) use only these three.
SERIES_SAFE3 = SERIES[:3]

_BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", _BLUE_RAMP)
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    "seq_orange", ["#fde4d6", "#fbc6a8", "#f6a376", "#eb6834", "#c44f21", "#8d3715"]
)
#: Diverging: blue <-> red through a neutral grey midpoint (never a hue at zero).
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#9c2423"]
)

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}


def use_house_style() -> None:
    """Apply the project's matplotlib rcParams. Call once per session."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": config.FIG_DPI,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            # Grid lines belong behind the marks, never across them.
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "text.color": INK,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
        }
    )


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """
    Left-aligned title with an optional muted one-line explanation beneath.

    The subtitle is drawn in axes coordinates just above the frame, so the
    title itself is pushed up by an extra pad to leave room for it.
    """
    ax.set_title(title, color=INK, loc="left", pad=24 if subtitle else 10)
    if subtitle:
        ax.text(
            0.0, 1.012, subtitle, transform=ax.transAxes,
            fontsize=9, color=INK_SECONDARY, va="bottom", ha="left",
        )


def save(fig, name: str, *, close: bool = True) -> Path:
    """Write a figure to ``artifacts/figures`` and return its path."""
    path = config.FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    if close:
        plt.close(fig)
    return path


def annotate_covid(ax, y_frac: float = 0.92, label: str = "COVID-19 lockdown") -> None:
    """Mark March 2020 on a monthly time axis."""
    import datetime as dt

    x = dt.date(2020, 3, 15)
    ax.axvline(x, color=INK_MUTED, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.text(
        x, ax.get_ylim()[1] * y_frac, f"  {label}",
        color=INK_SECONDARY, fontsize=9, va="top", ha="left",
    )


def thousands(ax, axis: str = "y") -> None:
    """Human-readable tick labels (1.2M, 340k)."""

    def fmt(v, _pos):
        if abs(v) >= 1e6:
            return f"{v / 1e6:g}M"
        if abs(v) >= 1e3:
            return f"{v / 1e3:g}k"
        return f"{v:g}"

    getattr(ax, f"{axis}axis").set_major_formatter(mpl.ticker.FuncFormatter(fmt))


def bar_labels(ax, bars, fmt: str = "{:.2f}", *, selective: int | None = None) -> None:
    """
    Direct-label bars. ``selective`` labels only the n best/worst bars, which
    keeps the figure readable when there are many categories.
    """
    heights = [b.get_height() for b in bars]
    if selective is not None and len(bars) > selective:
        order = np.argsort(heights)
        keep = set(order[:1].tolist() + order[-selective:].tolist())
    else:
        keep = set(range(len(bars)))
    for i, b in enumerate(bars):
        if i not in keep:
            continue
        ax.annotate(
            fmt.format(b.get_height()),
            (b.get_x() + b.get_width() / 2, b.get_height()),
            textcoords="offset points", xytext=(0, 3),
            ha="center", fontsize=8.5, color=INK_SECONDARY,
        )
