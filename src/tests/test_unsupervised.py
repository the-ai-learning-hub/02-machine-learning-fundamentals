"""Small tests for ``src.unsupervised`` (notebook 03). Run: ``uv run pytest -q src/tests/test_unsupervised.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage

from src.unsupervised import (
    NOISE_COLOR,
    animate_kmeans,
    cluster_colors,
    leaf_colors,
    match_labels,
    plot_clusters,
    plot_dendrogram,
    plot_silhouette,
)

RNG = np.random.default_rng(0)
X = np.vstack([RNG.normal(c, 0.3, size=(10, 2)) for c in [(0, 0), (4, 0), (0, 4)]])
LABELS = np.repeat([0, 1, 2], 10)


def test_match_labels_finds_best_pairing_and_noise() -> None:
    truth = np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 2)
    labels = np.array([2, 2, 2, 0, 0, -1, 1, 1])
    assert match_labels(labels, truth) == {2: "a", 0: "b", 1: "c", -1: "noise"}


def test_cluster_colors_marks_noise() -> None:
    cols = cluster_colors([0, -1, 1])
    assert cols[1] == NOISE_COLOR and cols[0] != cols[2]


def test_leaf_colors_cover_every_point() -> None:
    fig, ax = plt.subplots()
    d = plot_dendrogram(ax, linkage(X, "ward"), cut=3.0)
    cols = leaf_colors(d, len(X))
    plt.close(fig)
    assert len(cols) == len(X)
    assert len(set(cols)) == 3  # three well separated blobs → three colours below the cut


def test_plots_and_animation_run() -> None:
    fig, (a1, a2) = plt.subplots(1, 2)
    plot_clusters(a1, X[:, 0], X[:, 1], np.r_[LABELS[:-1], -1], centers=np.zeros((3, 2)))
    plot_silhouette(a2, RNG.uniform(0, 1, len(X)), LABELS, mean=0.5)
    plt.close(fig)
    hist = [{"step": "start", "centers": X[:3], "labels": None, "inertia": None},
            {"step": "assign", "centers": X[:3], "labels": LABELS, "inertia": 1.0}]
    html = animate_kmeans(X, hist)
    assert "<script" in html
