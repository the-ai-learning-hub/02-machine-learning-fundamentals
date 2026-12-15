"""Shared helpers for Lesson 02 · Machine Learning: fundamentals (The AI Learning Hub).

Modules
-------
paths               Locate the repository root and the ``data/`` folder (local or Colab).
data                Load the lesson datasets (downloaded once from the GitHub Release ``data-v1``).
style               Shared Matplotlib/seaborn style and palette.
sup_regression      Notebook 01 · house prices (features, plots, interactive controls).
sup_classification  Notebook 02 · Titanic (features, plots, interactive controls).
unsupervised        Notebook 03 · penguins (clustering and PCA plots, K-Means animation).
gridworld           Notebook 04 · gridworld, Q-learning helpers and the play-with-buttons widget.
dino                Notebook 05 · the dinosaur runner game, drawings and animations.

Importing this package has no side effects (no plotting style is applied, nothing is downloaded).
"""

__all__ = ["paths", "data", "style", "sup_regression", "sup_classification", "unsupervised",
           "gridworld", "dino"]
