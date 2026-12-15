"""Plot helpers for notebook 03 (unsupervised learning with Palmer Penguins).

The machine-learning logic (fit, predict, metrics) lives in the notebook; this
module only keeps the long plotting code and a tiny helper for interactive
figures that also look right when the notebook is viewed statically (GitHub).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette
from scipy.optimize import linear_sum_assignment

from src.style import CYCLE, PALETTE

#: The four body measurements used for clustering.
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

#: Axis labels for each measurement.
LABELS = {
    "bill_length_mm": "bill length (mm)",
    "bill_depth_mm": "bill depth (mm)",
    "flipper_length_mm": "flipper length (mm)",
    "body_mass_g": "body mass (g)",
}

NOISE_COLOR = PALETTE["ink"]


def cluster_colors(labels: Sequence[int]) -> list[str]:
    """One colour per point: CYCLE by cluster id, dark ink for DBSCAN noise (-1)."""
    return [NOISE_COLOR if lab < 0 else CYCLE[int(lab) % len(CYCLE)] for lab in labels]


# --------------------------------------------------------------------------- interactivity
class _WidgetView:
    """Wrap a widget so the saved notebook shows a friendly text instead of ``HBox(children=…)``."""

    def __init__(self, widget, note: str) -> None:
        self.widget = widget
        self.note = note

    def _repr_mimebundle_(self, **kwargs):
        bundle = self.widget._repr_mimebundle_(**kwargs)
        bundle["text/plain"] = self.note
        return bundle


def live(render: Callable, note: str = "🎛️ Interactive controls: run the notebook to use them.", **controls):
    """Show ``controls`` (ipywidgets) and the figure ``render(**values)`` below them.

    The figure is a normal output (so it is saved with the notebook and visible on GitHub);
    when a control changes, the same output is updated in place. ``render`` returns a
    Matplotlib figure or a tuple ``(figure, html_string)``.
    """
    import ipywidgets as widgets
    from IPython.display import HTML, display

    for c in controls.values():
        if hasattr(c, "continuous_update"):
            c.continuous_update = False
    box = widgets.HBox(list(controls.values()), layout=widgets.Layout(flex_flow="row wrap"))
    display(_WidgetView(box, note))

    def _draw():
        out = render(**{name: c.value for name, c in controls.items()})
        fig, html = out if isinstance(out, tuple) else (out, "")
        plt.close(fig)
        return fig, HTML(html)

    fig, html = _draw()
    fig_handle = display(fig, display_id=True)
    html_handle = display(html, display_id=True)

    def _update(_change=None):
        fig, html = _draw()
        fig_handle.update(fig)
        html_handle.update(html)

    for c in controls.values():
        c.observe(_update, names="value")


# --------------------------------------------------------------------------- scatter plots
def plot_clusters(ax, x, y, labels=None, centers=None, title: str = "", xlabel: str = "", ylabel: str = "",
                  size: float = 28, legend: bool = True, names: dict | None = None):
    """Scatter coloured by cluster (noise = dark ✕), optional centroids as big ✕."""
    x, y = np.asarray(x), np.asarray(y)
    if labels is None:
        ax.scatter(x, y, s=size, color=PALETTE["grey"], alpha=0.7, edgecolor="white", linewidth=0.4)
    else:
        labels = np.asarray(labels)
        for lab in sorted(set(labels.tolist())):
            m = labels == lab
            if lab < 0:
                ax.scatter(x[m], y[m], s=size * 1.3, marker="x", color=NOISE_COLOR, linewidth=1.4,
                           label=f"noise ({m.sum()})")
            else:
                name = names.get(lab, f"group {lab}") if names else f"group {lab}"
                ax.scatter(x[m], y[m], s=size, color=CYCLE[int(lab) % len(CYCLE)], alpha=0.8,
                           edgecolor="white", linewidth=0.4, label=f"{name} ({m.sum()})")
    if centers is not None:
        centers = np.asarray(centers)
        ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=260, color=[CYCLE[i % len(CYCLE)] for i in range(len(centers))],
                   edgecolor=PALETTE["ink"], linewidth=1.8, zorder=5)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if legend and labels is not None:
        ax.legend(fontsize=9, loc="best", markerscale=1.0)
    return ax


def animate_kmeans(X2, history, xlabel: str = "", ylabel: str = "", interval: int = 1100):
    """Animate the K-Means *assign → update* loop recorded in ``history``.

    ``history`` is a list of dicts with keys ``step`` ("start", "assign", "update"),
    ``centers`` (k×2), ``labels`` (n, or None) and ``inertia`` (float or None).
    Returns an HTML string (JS player) ready for ``IPython.display.HTML``.
    """
    X2 = np.asarray(X2)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=80)
    pad = 0.3
    xlim = (X2[:, 0].min() - pad, X2[:, 0].max() + pad)
    ylim = (X2[:, 1].min() - pad, X2[:, 1].max() + pad)

    def draw(i):
        ax.clear()
        h = history[i]
        cols = PALETTE["grey"] if h["labels"] is None else cluster_colors(h["labels"])
        ax.scatter(X2[:, 0], X2[:, 1], s=22, c=cols, alpha=0.75, edgecolor="white", linewidth=0.3)
        if i > 0 and h["step"] == "update":  # trail from the previous centroids
            prev = history[i - 1]["centers"]
            for (x0, y0), (x1, y1) in zip(prev, h["centers"]):
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=1.6))
        c = np.asarray(h["centers"])
        ax.scatter(c[:, 0], c[:, 1], marker="X", s=280, color=CYCLE[: len(c)], edgecolor=PALETTE["ink"],
                   linewidth=1.8, zorder=5)
        inert = "" if h["inertia"] is None else f" · inertia = {h['inertia']:.1f}"
        ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
        ax.set_title(f"Step {i}: {h['step']}{inert}", fontsize=12)

    anim = FuncAnimation(fig, draw, frames=len(history), interval=interval)
    html = anim.to_jshtml(default_mode="once")
    plt.close(fig)
    return html


# --------------------------------------------------------------------------- metrics plots
def plot_silhouette(ax, sil_values, labels, mean: float | None = None):
    """Classic silhouette plot: one horizontal bar per point, grouped by cluster."""
    sil_values, labels = np.asarray(sil_values), np.asarray(labels)
    y0 = 0
    for lab in sorted(set(labels.tolist())):
        vals = np.sort(sil_values[labels == lab])
        ax.barh(np.arange(y0, y0 + len(vals)), vals, height=1.0, color=CYCLE[lab % len(CYCLE)], edgecolor="none")
        ax.text(-0.05, y0 + len(vals) / 2, str(lab), ha="right", va="center", fontsize=10)
        y0 += len(vals) + 8
    if mean is not None:
        ax.axvline(mean, color=PALETTE["red"], ls="--", lw=1.5, label=f"mean = {mean:.2f}")
        ax.legend(loc="lower right", fontsize=9)
    ax.set(xlim=(-0.3, 1), yticks=[], xlabel="silhouette of each penguin", ylabel="group")
    return ax


def plot_dendrogram(ax, Z, cut: float | None = None, labels=None, leaf_font: int = 9):
    """Dendrogram coloured below ``cut`` (if given) with a red horizontal cut line.

    Returns scipy's dendrogram dict (``leaves`` and ``leaves_color_list`` let you colour
    the same points in a scatter plot).
    """
    set_link_color_palette(list(CYCLE[:7]))
    d = dendrogram(Z, ax=ax, color_threshold=cut if cut is not None else 0,
                   above_threshold_color=PALETTE["grey"], labels=labels,
                   no_labels=labels is None, leaf_font_size=leaf_font)
    set_link_color_palette(None)
    if cut is not None:
        ax.axhline(cut, color=PALETTE["red"], ls="--", lw=2)
    ax.set_ylabel("merge distance")
    ax.grid(axis="x", visible=False)
    return d


def leaf_colors(dendro: dict, n: int) -> list[str]:
    """Colour of each original point (index 0..n-1) as drawn in the dendrogram."""
    cols = [PALETTE["grey"]] * n
    for leaf, col in zip(dendro["leaves"], dendro["leaves_color_list"]):
        cols[leaf] = col
    return cols


# --------------------------------------------------------------------------- PCA plots
def plot_pca_rotation(X2, xlabel: str, ylabel: str):
    """Two panels: standardised 2-D data with the PC arrows, and the same data in the rotated axes."""
    from sklearn.decomposition import PCA

    X2 = np.asarray(X2)
    pca = PCA(2).fit(X2)
    S = pca.transform(X2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    a1.scatter(X2[:, 0], X2[:, 1], s=18, color=PALETTE["grey"], alpha=0.6)
    for vec, var, col, name in zip(pca.components_, pca.explained_variance_, [PALETTE["red"], PALETTE["blue"]],
                                   ["PC1", "PC2"]):
        v = vec * 2 * np.sqrt(var)
        a1.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=3))
        a1.text(*(v * 1.12), name, color=col, fontsize=13, fontweight="bold", ha="center", va="center")
    a1.set(xlabel=xlabel, ylabel=ylabel, title="Original axes + PCA directions", aspect="equal")
    a2.scatter(S[:, 0], S[:, 1], s=18, color=PALETTE["grey"], alpha=0.6)
    a2.axhline(0, color=PALETTE["blue"], lw=1)
    a2.axvline(0, color=PALETTE["red"], lw=1)
    r = pca.explained_variance_ratio_
    a2.set(xlabel=f"PC1 ({r[0]:.0%} of the variance)", ylabel=f"PC2 ({r[1]:.0%})",
           title="The same points, rotated axes", aspect="equal")
    fig.tight_layout()
    return fig, pca


def plot_scree(ax, ratios):
    """Bar per component + cumulative line (explained variance)."""
    ratios = np.asarray(ratios)
    idx = np.arange(1, len(ratios) + 1)
    ax.bar(idx, ratios * 100, color=PALETTE["blue"], alpha=0.85, label="each component")
    ax.plot(idx, np.cumsum(ratios) * 100, "o-", color=PALETTE["yellow"], lw=2.5, label="cumulative")
    for i, (r, c) in enumerate(zip(ratios, np.cumsum(ratios)), start=1):
        ax.text(i, r * 100 + 2, f"{r:.0%}", ha="center", fontsize=10)
        ax.text(i, c * 100 + 3, f"{c:.0%}", ha="center", fontsize=9, color=PALETTE["yellow"])
    ax.set(xticks=idx, xticklabels=[f"PC{i}" for i in idx], ylim=(0, 110), ylabel="% of the variance",
           title="How much information does each component keep?")
    ax.legend(loc="center right")
    return ax


def plot_biplot(ax, scores, components, names, labels=None, scale: float = 2.6):
    """PC1 × PC2 scatter with one arrow per original variable (its loading)."""
    scores = np.asarray(scores)
    if labels is None:
        ax.scatter(scores[:, 0], scores[:, 1], s=16, color=PALETTE["grey"], alpha=0.5)
    else:
        ax.scatter(scores[:, 0], scores[:, 1], s=16, c=cluster_colors(labels), alpha=0.6)
    for (lx, ly), name in zip(np.asarray(components)[:2].T, names):
        ax.annotate("", xy=(lx * scale, ly * scale), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["ink"], lw=2))
        ax.text(lx * scale * 1.15, ly * scale * 1.15, name, fontsize=10, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.axhline(0, color=PALETTE["grey"], lw=0.8)
    ax.axvline(0, color=PALETTE["grey"], lw=0.8)
    ax.set(xlabel="PC1", ylabel="PC2", title="Biplot: penguins (dots) and measurements (arrows)")
    return ax


# --------------------------------------------------------------------------- reveal
def match_labels(labels, truth) -> dict:
    """Map each cluster id to the true class it overlaps most (Hungarian matching).

    Clusters left without a partner (more clusters than classes) map to their majority class;
    noise (-1) maps to ``"noise"``.
    """
    labels, truth = np.asarray(labels), np.asarray(truth)
    clusters = sorted(c for c in set(labels.tolist()) if c >= 0)
    classes = sorted(set(truth.tolist()))
    counts = np.array([[np.sum((labels == c) & (truth == t)) for t in classes] for c in clusters])
    rows, cols = linear_sum_assignment(-counts)
    mapping = {clusters[r]: classes[c] for r, c in zip(rows, cols)}
    for i, c in enumerate(clusters):
        mapping.setdefault(c, classes[int(counts[i].argmax())])
    if -1 in labels:
        mapping[-1] = "noise"
    return mapping
