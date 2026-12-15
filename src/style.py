"""Shared plotting style and palette for every notebook of Lesson 02.

Usage (first code cell after the setup)::

    from src.style import set_style, PALETTE
    set_style()
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

#: Named colours, matching the lesson slides.
PALETTE = {
    "blue": "#3b82f6",
    "green": "#22a06b",
    "red": "#e5484d",
    "yellow": "#f5a524",
    "violet": "#8b5cf6",
    "teal": "#14b8a6",
    "pink": "#ec4899",
    "grey": "#6b7280",
    "ink": "#1f2937",
}

#: Default order for categorical series (models, clusters, classes …).
CYCLE = [PALETTE[k] for k in ("blue", "red", "green", "yellow", "violet", "teal", "pink", "grey")]


def set_style() -> None:
    """Clean, readable style for projecting in class (large fonts, light grid)."""
    sns.set_theme(style="whitegrid", context="notebook", palette=CYCLE)
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.figsize": (9, 5),
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
    })
