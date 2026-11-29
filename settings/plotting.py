"""House style for the static figures (light background, print-friendly)."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2, GRID, AXIS = "#0b0b0b", "#52514e", "#ecebe8", "#c9c8c3"
SERIES_1 = "#2a78d6"   # single-series blue
REF = "#8a8984"        # reference lines
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#e34948", "#f0efec", "#2a78d6"])


def use_house_style():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def rate_panel(ax, rates, labels, title, overall, ymax=55, ns=None, small_n=300):
    """Low-LS share by band: dots joined by a thin line, overall rate as a dashed reference.

    If `ns` is given, bands with fewer than `small_n` students get their n printed above the dot.
    """
    xs = list(range(len(rates)))
    ax.plot(xs, rates.values, color=SERIES_1, marker="o", markersize=6, linewidth=1.8, zorder=3)
    ax.axhline(overall, color=REF, linestyle="--", linewidth=1, zorder=1)
    if ns is not None:
        for x, r, n in zip(xs, rates.values, ns):
            if n < small_n:
                ax.annotate(f"n={n}", (x, r), textcoords="offset points", xytext=(0, 7), ha="center",
                            fontsize=7, color=INK_2)
    ax.set_xticks(xs, labels, fontsize=7.5)
    ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.set_ylim(0, ymax)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.tick_params(axis="both", length=0)
