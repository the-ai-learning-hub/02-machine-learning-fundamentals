"""Helpers for notebook 01 (house prices, regression).

The machine-learning logic (split, fit, predict, metrics) stays visible in the notebook.
This module only keeps:

* data loading with readable column names (``load_houses``);
* the feature-engineering transformer (``NewFeatures``), which must live in a module
  so the saved pipeline can be loaded again with ``joblib``;
* long plotting functions and a small helper to make ``ipywidgets`` controls that also
  leave a static figure in the saved notebook (``link_controls``).
"""

from __future__ import annotations

import re
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree

from src.data import load_housing
from src.style import CYCLE, PALETTE

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

#: Kaggle column -> readable column name used in the notebook.
COLUMNS = {
    "price": "price",
    "area": "area",
    "bedrooms": "bedrooms",
    "bathrooms": "bathrooms",
    "stories": "stories",
    "mainroad": "main_road",
    "guestroom": "guest_room",
    "basement": "basement",
    "hotwaterheating": "hot_water",
    "airconditioning": "air_conditioning",
    "parking": "parking",
    "prefarea": "preferred_area",
    "furnishingstatus": "furnishing",
}

NUMERIC = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY = ["main_road", "guest_room", "basement", "hot_water", "air_conditioning", "preferred_area"]
CATEGORICAL = ["furnishing"]
EXTRAS = ["guest_room", "basement", "hot_water", "air_conditioning"]


def load_houses() -> pd.DataFrame:
    """Housing Prices Dataset (Kaggle) with readable column names (values stay ``yes``/``no``)."""
    return load_housing().rename(columns=COLUMNS)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

#: Every new feature the transformer knows how to build, with a short description.
NEW_FEATURES = {
    "log_area": "logarithm of the area (each extra ft² is worth less in a house that is already big)",
    "area_per_bedroom": "area ÷ number of bedrooms (how spacious the bedrooms are)",
    "n_extras": "number of extras: guest room, basement, hot water, air conditioning (0 to 4)",
    "rooms": "bedrooms + bathrooms",
    "big_house": "1 if the area is in the top quarter of the training set (≥ 75th percentile), else 0",
    "ac_x_area": "the area if it has air conditioning, 0 if not (interaction)",
}


class NewFeatures(BaseEstimator, TransformerMixin):
    """Add engineered columns to the house table.

    ``new`` chooses which ones (keys of ``NEW_FEATURES``). Only ``big_house`` learns
    something from the data (the 75th percentile of the area), and it learns it in ``fit``,
    i.e. only from the training rows when used inside a ``Pipeline``.
    """

    def __init__(self, new: tuple[str, ...] = ("log_area", "n_extras", "rooms")):
        self.new = new

    def fit(self, X: pd.DataFrame, y=None):
        unknown = set(self.new) - set(NEW_FEATURES)
        if unknown:
            raise ValueError(f"Unknown features: {sorted(unknown)}")
        self.big_threshold_ = float(X["area"].quantile(0.75))
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        has = lambda col: (X[col] == "yes").astype(int)  # noqa: E731
        builders = {
            "log_area": lambda: np.log(X["area"]),
            "area_per_bedroom": lambda: X["area"] / X["bedrooms"],
            "n_extras": lambda: sum(has(c) for c in EXTRAS),
            "rooms": lambda: X["bedrooms"] + X["bathrooms"],
            "big_house": lambda: (X["area"] >= self.big_threshold_).astype(int),
            "ac_x_area": lambda: has("air_conditioning") * X["area"],
        }
        for name in self.new:
            X[name] = builders[name]()
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*self.feature_names_in_, *self.new], dtype=object)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def fmt_m(value: float, decimals: int = 2) -> str:
    """Price in millions: 4766729 -> '4.77 M'."""
    return f"{value / 1e6:.{decimals}f} M"


def fmt_pct(value: float, decimals: int = 1) -> str:
    """0.1543 -> '15.4 %'."""
    return f"{100 * value:.{decimals}f} %"


_AXIS_M = FuncFormatter(lambda v, _: f"{v / 1e6:g}")


def _price_axis(ax, axis_name: str = "y") -> None:
    (ax.yaxis if axis_name == "y" else ax.xaxis).set_major_formatter(_AXIS_M)


# ---------------------------------------------------------------------------
# Charts: understanding the data
# ---------------------------------------------------------------------------


def plot_price_distribution(price: pd.Series) -> Figure:
    """Histogram of the price on a normal axis (left) and on a logarithmic axis (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    log_bins = np.logspace(np.log10(price.min()), np.log10(price.max()), 31)
    for ax, bins, title in [(axes[0], 30, "Price (normal axis): long tail to the right"),
                            (axes[1], log_bins, "Same prices, logarithmic axis: more symmetric")]:
        ax.hist(price, bins=bins, color=PALETTE["blue"], alpha=0.75, edgecolor="white")
        ax.axvline(price.mean(), color=PALETTE["red"], ls="--", lw=2, label=f"mean {fmt_m(price.mean())}")
        ax.axvline(price.median(), color=PALETTE["green"], lw=2, label=f"median {fmt_m(price.median())}")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("number of houses")
        ax.set_xlabel("price (millions)")
        ax.legend()
    axes[1].set_xscale("log")
    axes[1].set_xticks([2e6, 3e6, 4e6, 6e6, 8e6, 12e6])
    axes[1].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    for ax in axes:
        _price_axis(ax, "x")
    fig.tight_layout()
    return fig


def plot_price_vs_features(df: pd.DataFrame) -> Figure:
    """Price vs area (scatter) and price by each yes/no feature (boxplots)."""
    fig = plt.figure(figsize=(14, 6.5))
    grid = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 1])
    ax = fig.add_subplot(grid[:, 0])
    colors = df["air_conditioning"].map({"yes": PALETTE["red"], "no": PALETTE["blue"]})
    ax.scatter(df["area"], df["price"], c=colors, s=18, alpha=0.6)
    for txt, color in [("with air conditioning", PALETTE["red"]), ("without air conditioning", PALETTE["blue"])]:
        ax.scatter([], [], c=color, label=txt)
    ax.legend(loc="upper left")
    ax.set_xlabel("area (ft²)")
    ax.set_ylabel("price (millions)")
    ax.set_title("Price vs area")
    _price_axis(ax)
    columns = BINARY + ["furnishing", "bedrooms", "bathrooms"]
    for i, col in enumerate(columns[:8]):
        a = fig.add_subplot(grid[i // 4, 1 + i % 4])
        order = sorted(df[col].unique())
        data = [df.loc[df[col] == v, "price"] for v in order]
        a.boxplot(data, widths=0.6, showfliers=False, patch_artist=True,
                  boxprops={"facecolor": "#dbeafe", "edgecolor": PALETTE["ink"]},
                  medianprops={"color": PALETTE["red"], "lw": 2})
        a.set_xticks(range(1, len(order) + 1), [str(v).replace("furnished", "furn.") for v in order],
                     fontsize=9)
        a.set_title(col, fontsize=11)
        _price_axis(a)
        a.tick_params(axis="y", labelsize=9)
    fig.suptitle("Price (millions) by feature", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_price_correlation(numeric_table: pd.DataFrame, target: str = "price") -> Figure:
    """Correlation of every column with the target (bars) and full heatmap (lower triangle)."""
    corr = numeric_table.corr()
    target_corr = corr[target].drop(target).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [1, 1.8]})
    colors = [PALETTE["red"] if v < 0 else PALETTE["blue"] for v in target_corr]
    axes[0].barh(target_corr.index, target_corr.values, color=colors)
    for i, v in enumerate(target_corr.values):
        axes[0].text(v + (0.01 if v >= 0 else -0.01), i, f"{v:.2f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=9)
    axes[0].set_title("Correlation with the price")
    axes[0].set_xlim(min(-0.1, target_corr.min() - 0.1), target_corr.max() + 0.12)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    import seaborn as sns
    sns.heatmap(corr, mask=mask, cmap="vlag", vmin=-1, vmax=1, annot=True, fmt=".1f",
                annot_kws={"size": 9}, cbar_kws={"shrink": 0.7}, ax=axes[1], square=False)
    axes[1].set_title("All correlations (training)")
    axes[1].tick_params(labelsize=10.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Charts: models
# ---------------------------------------------------------------------------


def plot_true_vs_pred(y_true, y_pred, title: str = "", ax=None, color: str | None = None):
    """Scatter of real vs predicted price with the 'perfect prediction' diagonal."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y_true, y_pred, s=16, alpha=0.55, color=color or PALETTE["blue"])
    lim = [min(np.min(y_true), np.min(y_pred)) * 0.95, max(np.max(y_true), np.max(y_pred)) * 1.03]
    ax.plot(lim, lim, color=PALETTE["red"], ls="--", lw=1.8, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual price (millions)")
    ax.set_ylabel("predicted price (millions)")
    _price_axis(ax)
    _price_axis(ax, "x")
    ax.legend(loc="upper left")
    ax.set_title(title)
    return ax


def plot_residuals(y_true, y_pred, title: str = "", ax=None):
    """Residuals (real - predicted) against the predicted price."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5))
    residual = np.asarray(y_true) - np.asarray(y_pred)
    ax.scatter(y_pred, residual, s=16, alpha=0.55, color=PALETTE["violet"])
    ax.axhline(0, color=PALETTE["red"], ls="--", lw=1.8)
    ax.set_xlabel("predicted price (millions)")
    ax.set_ylabel("residual = actual − predicted (millions)")
    _price_axis(ax)
    _price_axis(ax, "x")
    ax.set_title(title)
    return ax


def plot_true_pred_residuals(y_true, y_pred, name: str) -> Figure:
    """Real vs predicted and residuals side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_true_vs_pred(y_true, y_pred, f"{name}: actual vs predicted", ax=axes[0])
    plot_residuals(y_true, y_pred, f"{name}: residuals", ax=axes[1])
    fig.tight_layout()
    return fig


def feature_names(model) -> list[str]:
    """Column names that reach the final estimator of a (log-)pipeline built in the notebook."""
    pipe = getattr(model, "regressor_", model)
    return list(pipe[:-1].get_feature_names_out())


def plot_bars(values: pd.Series, title: str, xlabel: str, top: int | None = None,
                neg_color: str = PALETTE["red"], pos_color: str = PALETTE["blue"], fmt: str = "{:.2f}",
                ax=None, sort: bool = True):
    """Horizontal bars (sorted unless ``ordenar=False``) with value labels (coefficients, importances …)."""
    if sort:
        values = values.sort_values(key=np.abs if (values < 0).any() else None)
    if top:
        values = values.iloc[-top:]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.38 * len(values) + 1.2))
    colors = [neg_color if v < 0 else pos_color for v in values]
    ax.barh(np.arange(len(values)), values.values, color=colors)
    ax.set_yticks(np.arange(len(values)), values.index)
    span = np.abs(values.values).max()
    for i, v in enumerate(values.values):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), i, fmt.format(v),
                va="center", ha="left" if v >= 0 else "right", fontsize=9)
    lo = min(0, values.min()) - 0.18 * span
    hi = max(0, values.max()) + 0.18 * span
    ax.set_xlim(lo, hi)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    return ax


def plot_coef_compared(coefs: pd.DataFrame, title: str) -> Figure:
    """Grouped horizontal bars: one column of ``coefs`` per model."""
    coefs = coefs.loc[coefs.abs().max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(coefs) + 1.5))
    height = 0.8 / coefs.shape[1]
    y = np.arange(len(coefs))
    for j, col in enumerate(coefs.columns):
        ax.barh(y + j * height - 0.4 + height / 2, coefs[col], height=height, label=col, color=CYCLE[j])
    ax.set_yticks(y, coefs.index)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.legend(loc="lower right")
    ax.set_title(title)
    ax.set_xlabel("coefficient (log-price scale)")
    fig.tight_layout()
    return fig


def plot_lasso_path(alphas, coefs: pd.DataFrame, chosen_alpha: float,
                    title: str = "Lasso: the coefficients go to zero one by one") -> Figure:
    """Coefficient path (Lasso or Ridge): each line is one coefficient as the penalty grows."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    final = coefs.iloc[0].abs().sort_values(ascending=False)
    highlight = list(final.index[:6])
    for col in coefs.columns:
        if col in highlight:
            ax.plot(alphas, coefs[col], lw=2.2, label=col)
        else:
            ax.plot(alphas, coefs[col], lw=1, color="#c3c9d2")
    ax.axvline(chosen_alpha, color=PALETTE["ink"], ls="--", lw=1.5)
    ax.text(chosen_alpha, ax.get_ylim()[1] * 0.95, f"  α = {chosen_alpha:g}", fontsize=10)
    ax.axhline(0, color=PALETTE["ink"], lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("α (strength of the penalty) →")
    ax.set_ylabel("coefficient")
    ax.set_title(title)
    ax.legend(fontsize=9, ncol=2, title="6 largest (grey: the rest)", title_fontsize=9)
    fig.tight_layout()
    return fig


def plot_k_curve(ks, rmse_val, chosen_k: int) -> Figure:
    """kNN: validation RMSE as a function of k."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(ks, rmse_val, marker="o", color=PALETTE["blue"], lw=2)
    i = list(ks).index(chosen_k)
    ax.scatter([chosen_k], [rmse_val[i]], s=160, color=PALETTE["yellow"], zorder=3,
               edgecolor=PALETTE["ink"], label=f"k = {chosen_k}")
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("validation RMSE (millions)")
    _price_axis(ax)
    ax.set_title("kNN: few neighbours = noise; many = an average that is too general")
    ax.legend()
    fig.tight_layout()
    return fig


_RE_COND = re.compile(r"^(.+?) <= (-?[\d.]+)$")


def draw_tree(tree, names: list[str], ax=None, log_target: bool = True, fontsize: int = 10):
    """Draw a small regression tree with readable labels (price in millions, 'n houses')."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 6))
    texts = plot_tree(tree, feature_names=names, filled=True, rounded=True, impurity=False,
                       fontsize=fontsize, ax=ax, precision=3)
    for t in texts:
        new_lines = []
        for line in t.get_text().split("\n"):
            m = _RE_COND.match(line)
            if m:
                name, threshold = m.group(1), float(m.group(2))
                if name.endswith("_yes") and abs(threshold - 0.5) < 1e-9:
                    line = f"{name[:-4]} = no?"
                elif name == "log_area":
                    line = f"area ≤ {np.exp(threshold):,.0f}?"
                elif name.startswith("furnishing_"):
                    line = f"not «{name[11:]}»?"
                else:
                    line = f"{name} ≤ {threshold:g}?"
            elif line.startswith("samples = "):
                line = f"{line.split(' = ')[1]} houses"
            elif line.startswith("value = "):
                v = float(line.split(" = ")[1])
                line = f"price ≈ {fmt_m(np.exp(v) if log_target else v)}"
            new_lines.append(line)
        t.set_text("\n".join(new_lines))
    for t in ax.texts:  # labels on the root arrows ("True" / "False")
        if t.get_text().strip() in ("True", "False"):
            t.set_text("yes  " if t.get_text().strip() == "True" else "  no")
    return ax


def plot_depth(depths, rmse_train, rmse_val, chosen: int, tree=None, names=None,
               log_target: bool = True) -> Figure:
    """Overfitting picture: train vs validation error per depth (+ the tree, if small)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1, 1.25]})
    ax = axes[0]
    ax.plot(depths, rmse_train, marker="o", color=PALETTE["blue"], lw=2, label="training")
    ax.plot(depths, rmse_val, marker="o", color=PALETTE["red"], lw=2, label="validation")
    i = list(depths).index(chosen)
    ax.axvline(chosen, color=PALETTE["yellow"], lw=6, alpha=0.45)
    ax.text(0.97, 0.62, f"max_depth = {chosen}\ntraining: {fmt_m(rmse_train[i])}\nvalidation: {fmt_m(rmse_val[i])}",
            transform=ax.transAxes, ha="right", va="center", fontsize=11,
            bbox={"boxstyle": "round", "fc": "white", "ec": PALETTE["grey"]})
    ax.set_xlabel("maximum tree depth (max_depth)")
    ax.set_ylabel("RMSE (millions)")
    _price_axis(ax)
    ax.set_title("Training always goes down; validation does not")
    ax.legend(loc="lower left")
    if tree is not None and chosen <= 3:
        draw_tree(tree, names, ax=axes[1], log_target=log_target, fontsize=11 if chosen == 3 else 12)
        axes[1].set_title(f"The tree with max_depth = {chosen}")
    else:
        axes[1].axis("off")
        leaves = tree.get_n_leaves() if tree is not None else "?"
        axes[1].text(0.5, 0.5, f"max_depth = {chosen}\n{leaves} leaves (groups of houses)\n\n"
                     "too big to draw:\nit no longer reads as simple rules",
                     ha="center", va="center", fontsize=16, color=PALETTE["ink"])
    fig.tight_layout()
    return fig


def boosting_curve(model, X, y, random_state: int = 42):
    """Train/validation RMSE after each tree of a fitted-able log-target GB pipeline.

    Splits ``X, y`` (training data only) into 75 % / 25 %, fits a clone of ``model`` and uses
    ``staged_predict`` of the final GradientBoostingRegressor.
    """
    X_a, X_v, y_a, y_v = train_test_split(X, y, test_size=0.25, random_state=random_state)
    m = clone(model).fit(X_a, y_a)
    pipe = m.regressor_
    gb = pipe[-1]
    rmse = lambda yt, yl: float(np.sqrt(np.mean((yt - np.exp(yl)) ** 2)))  # noqa: E731
    train = [rmse(y_a, p) for p in gb.staged_predict(pipe[:-1].transform(X_a))]
    val = [rmse(y_v, p) for p in gb.staged_predict(pipe[:-1].transform(X_v))]
    return np.arange(1, len(train) + 1), np.array(train), np.array(val)


def plot_boosting_curve(n_trees, train, val) -> Figure:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(n_trees, train, color=PALETTE["blue"], lw=2, label="training")
    ax.plot(n_trees, val, color=PALETTE["red"], lw=2, label="validation")
    best = int(np.argmin(val))
    ax.scatter([n_trees[best]], [val[best]], s=140, color=PALETTE["yellow"], edgecolor=PALETTE["ink"],
               zorder=3, label=f"validation minimum: {n_trees[best]} trees")
    ax.set_xlabel("number of trees in the queue")
    ax.set_ylabel("RMSE (millions)")
    _price_axis(ax)
    ax.set_title("Gradient Boosting: each tree fixes a little of the error that is left")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_svr_tube(x_area, y_price, epsilon: float = 0.15, C: float = 1.0) -> Figure:
    """1-D illustration of SVR: log(price) vs log(area) with the epsilon tube."""
    from sklearn.svm import SVR

    x = np.log(np.asarray(x_area, dtype=float))
    y = np.log(np.asarray(y_price, dtype=float))
    mx, sx = x.mean(), x.std()
    my = y.mean()
    svr = SVR(kernel="rbf", C=C, epsilon=epsilon).fit(((x - mx) / sx)[:, None], y - my)
    grid_x = np.linspace(x.min(), x.max(), 200)
    centre = svr.predict(((grid_x - mx) / sx)[:, None]) + my
    outside = np.zeros(len(x), dtype=bool)
    outside[svr.support_] = True
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(np.exp(grid_x), np.exp(centre - epsilon), np.exp(centre + epsilon), color=PALETTE["yellow"],
                    alpha=0.25, label=f"tube ±ε (ε = {epsilon:g} in log ≈ ±{100 * (np.exp(epsilon) - 1):.0f} %)")
    ax.scatter(np.exp(x[~outside]), np.exp(y[~outside]), s=14, color="#9aa4b2", alpha=0.7, label="inside the tube: error ignored")
    ax.scatter(np.exp(x[outside]), np.exp(y[outside]), s=18, color=PALETTE["violet"], alpha=0.75,
               label=f"outside the tube: support vectors ({outside.sum()})")
    ax.plot(np.exp(grid_x), np.exp(centre), color=PALETTE["red"], lw=2.5, label="SVR prediction")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(_AXIS_M)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_yticks([2e6, 3e6, 5e6, 8e6, 12e6])
    ax.set_xticks([2000, 3000, 5000, 8000, 12000, 16000], ["2000", "3000", "5000", "8000", "12000", "16000"])
    ax.set_xlabel("area (ft², log scale)")
    ax.set_ylabel("price (millions, log scale)")
    ax.set_title("SVR with the area only: a curve with a «tube» of tolerance")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


def plot_alpha_curve(alphas, mae, chosen: float) -> Figure:
    """Ridge: validation MAE as a function of alpha, with the 'best + 1 %' tolerance line."""
    alphas, mae = np.asarray(alphas, dtype=float), np.asarray(mae, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(alphas, mae, marker="o", color=PALETTE["blue"], lw=2, label="cross-validation MAE")
    ax.axhline(mae.min() * 1.01, color=PALETTE["grey"], ls=":", lw=1.8, label="best MAE + 1 %")
    i = int(np.argmin(np.abs(alphas - chosen)))
    ax.scatter([alphas[i]], [mae[i]], s=170, color=PALETTE["yellow"], edgecolor=PALETTE["ink"], zorder=3,
               label=f"chosen: α = {chosen:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("α (strength of the Ridge penalty) →")
    ax.set_ylabel("MAE (millions)")
    _price_axis(ax)
    ax.set_title("Ridge: the error barely changes with a small α; a large α spoils it")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Charts: seeing what each model does
# ---------------------------------------------------------------------------


def plot_one_feature_line(area, price, n_errors: int = 14, seed: int = 0) -> Figure:
    """Linear regression with ONE feature: the least-squares line of price vs area, with some errors drawn."""
    x, y = np.asarray(area, float), np.asarray(price, float)
    slope, intercept = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.scatter(x, y, s=18, alpha=0.45, color=PALETTE["blue"], label="training houses")
    pick = np.random.default_rng(seed).choice(len(x), size=min(n_errors, len(x)), replace=False)
    ax.vlines(x[pick], y[pick], intercept + slope * x[pick], color=PALETTE["red"], lw=1.6,
              label="error of some houses (actual − line)")
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, intercept + slope * xs, color=PALETTE["yellow"], lw=3.5,
            label=f"best line: price ≈ {intercept / 1e6:.2f} M + {slope * 1000 / 1e6:.2f} M per 1,000 ft²")
    ax.set_xlabel("area (ft²)")
    ax.set_ylabel("price (millions)")
    _price_axis(ax)
    ax.set_title("Linear regression with one feature: the line with the smallest Σ error²")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_price_receipt(start: float, contributions: pd.Series, actual: float | None = None,
                       title: str = "Price receipt") -> Figure:
    """Waterfall: from the average house, add each feature's contribution to reach the prediction."""
    contributions = contributions[contributions.abs() >= 0.005e6]
    contributions = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    labels = ["average house", *contributions.index, "= this house"]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(labels) + 1.6))
    level = start
    ax.barh(0, start, color="#b8bec8")
    ax.text(start, 0, f"  {fmt_m(start)}", va="center", fontsize=11, fontweight="bold")
    for i, (name, c) in enumerate(contributions.items(), start=1):
        ax.barh(i, c, left=level, color=PALETTE["green"] if c >= 0 else PALETTE["red"])
        ax.text(max(level, level + c), i, f"  {'+' if c >= 0 else '−'}{abs(c) / 1e6:.2f} M", va="center", fontsize=10.5)
        level += c
    final = start + contributions.sum()
    ax.barh(len(labels) - 1, final, color=PALETTE["yellow"])
    ax.text(final, len(labels) - 1, f"  {fmt_m(final)}", va="center", fontsize=12, fontweight="bold")
    if actual is not None:
        ax.axvline(actual, color=PALETTE["ink"], ls="--", lw=1.5)
        ax.text(actual, -0.75, f"actual price {fmt_m(actual)}", ha="center", fontsize=10)
    ax.set_yticks(range(len(labels)), labels, fontsize=11)
    ax.invert_yaxis()
    hi = max(final, start, level, actual or 0, *(start + contributions.cumsum()))
    ax.set_xlim(0, hi * 1.22)
    _price_axis(ax, "x")
    ax.set_xlabel("price (millions)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_neighbours(area, price, house_area: float, neighbour_area, neighbour_price,
                    prediction: float, actual: float | None = None) -> Figure:
    """kNN: the training houses, the new house and the k neighbours whose prices are averaged."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.scatter(area, price, s=14, alpha=0.25, color=PALETTE["grey"], label="training houses")
    ax.scatter(neighbour_area, neighbour_price, s=110, color=PALETTE["violet"], edgecolor="white", zorder=3,
               label=f"its {len(neighbour_area)} nearest neighbours (most similar in everything)")
    ax.axhline(prediction, color=PALETTE["violet"], ls="--", lw=1.6)
    ax.scatter([house_area], [prediction], s=320, marker="*", color=PALETTE["yellow"], edgecolor=PALETTE["ink"],
               zorder=4, label=f"prediction ≈ mean of the neighbours = {fmt_m(prediction)}")
    if actual is not None:
        ax.scatter([house_area], [actual], s=120, marker="X", color=PALETTE["red"], zorder=4,
                   label=f"actual price = {fmt_m(actual)}")
    ax.set_xlabel("area (ft²)")
    ax.set_ylabel("price (millions)")
    _price_axis(ax)
    ax.set_title("kNN: a new house copies the price of the most similar ones")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    return fig


def plot_forest_votes(tree_predictions, forest_prediction: float, actual: float | None = None) -> Figure:
    """Random Forest: the prediction of every tree for one house and their mean."""
    v = np.asarray(tree_predictions, float)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.hist(v, bins=30, color=PALETTE["green"], alpha=0.7, edgecolor="white", label=f"{len(v)} trees, one guess each")
    ax.axvline(forest_prediction, color=PALETTE["yellow"], lw=4, label=f"forest = mean = {fmt_m(forest_prediction)}")
    if actual is not None:
        ax.axvline(actual, color=PALETTE["red"], lw=2.5, ls="--", label=f"actual price = {fmt_m(actual)}")
    ax.set_xlabel("predicted price (millions)")
    ax.set_ylabel("number of trees")
    _price_axis(ax, "x")
    ax.set_title(f"Each tree guesses differently ({fmt_m(v.min())} to {fmt_m(v.max())}); the mean is steadier")
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Metrics: table per model, final panel and validation vs test
# ---------------------------------------------------------------------------

#: Metric -> (arrow, True if larger is better, short name).
METRICS = {
    "MAE": ("↓", False, "mean absolute error"),
    "MSE": ("↓", False, "mean squared error"),
    "RMSE": ("↓", False, "root mean squared error"),
    "MAPE": ("↓", False, "mean absolute percentage error"),
    "R2": ("↑", True, "coefficient of determination"),
}
LABEL = {"MAE": "MAE", "MSE": "MSE", "RMSE": "RMSE", "MAPE": "MAPE", "R2": "R²"}


def fmt_m2(value: float, decimals: int = 2) -> str:
    """MSE in 'millions squared': 9.8e11 -> '0.98 M²'."""
    return f"{value / 1e12:.{decimals}f} M²"


def fmt_r2(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}"


def fmt_metric(metric: str, value: float) -> str:
    """Format one metric value the way the notebook writes it."""
    return {"MAE": fmt_m, "RMSE": fmt_m, "MSE": fmt_m2, "MAPE": fmt_pct, "R2": fmt_r2}[metric](value)


def reading(metric: str, value: float) -> str:
    """Plain-language reading of one metric value."""
    if metric == "MAE":
        return f"on average, the prediction is off by {fmt_m(value)} per house"
    if metric == "MSE":
        return "squared errors (unit M²): hard to read, it is the basis of the RMSE"
    if metric == "RMSE":
        return f"typical error of {fmt_m(value)}, giving more weight to big errors"
    if metric == "MAPE":
        return f"on average, it is off by {fmt_pct(value, 0)} of the actual price"
    if value <= 0:
        return "explains nothing: as good as (or worse than) always predicting the mean"
    return f"explains {100 * value:.0f} % of the variation in price"


def metrics_table(row: dict, reference: dict | None = None) -> pd.DataFrame:
    """One row per metric: direction (↓/↑), value, reading and (optionally) the baseline value."""
    rows = []
    for m, (arrow, _, name) in METRICS.items():
        d = {"metric": f"{LABEL[m]} {arrow}", "what it is": name, "value": fmt_metric(m, row[m])}
        if reference is not None:
            d["baseline"] = fmt_metric(m, reference[m])
        d["reading"] = reading(m, row[m])
        rows.append(d)
    return pd.DataFrame(rows).set_index("metric")


def show_metrics(name: str, results: dict, predictions: dict, y_true,
                     baseline: str = "Baseline (mean)", dpi: int = 72) -> None:
    """Show the metrics table of one model and its real-vs-predicted (out-of-fold) plot below.

    ``results[name]`` holds the cross-validated metrics and ``predictions[name]`` the out-of-fold
    predictions (both filled by ``evaluate`` in the notebook). The baseline column is added for
    every model except the baseline itself.
    """
    from IPython.display import Markdown, display

    row, y_pred = results[name], predictions[name]
    reference = results.get(baseline) if name != baseline else None
    display(Markdown(f"**📊 {name}: cross-validation metrics** (↓ lower is better · ↑ higher is better)"))
    display(metrics_table(row, reference))
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=dpi)
    plot_true_vs_pred(y_true, y_pred, f"{name}: actual vs predicted (out-of-fold)", ax=ax)
    ax.text(0.97, 0.04, f"MAE {fmt_m(row['MAE'])}\nMAPE {fmt_pct(row['MAPE'])}\nR² {fmt_r2(row['R2'], 2)}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
            bbox={"boxstyle": "round", "fc": "white", "ec": PALETTE["grey"]})
    fig.tight_layout()
    display(fig)
    plt.close(fig)


def _best(series: pd.Series, higher_better: bool) -> str:
    return series.idxmax() if higher_better else series.idxmin()


def plot_metrics_panel(table: pd.DataFrame, baseline: str = "Baseline (mean)") -> Figure:
    """Small multiples: one panel per metric, bars sorted best→worst, best green, baseline grey."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for ax, (m, (arrow, higher_better, _)) in zip(axes.flat, METRICS.items()):
        values = table[m].astype(float)
        scale = {"MAE": 1e6, "RMSE": 1e6, "MSE": 1e12}.get(m, 1)
        v = (values / scale).sort_values(ascending=not higher_better)  # best on top (last in barh)
        v = v.iloc[::-1]
        best = _best(values, higher_better)
        colors = [PALETTE["green"] if n == best else ("#b8bec8" if n == baseline else "#7c9cc4") for n in v.index]
        ax.barh(np.arange(len(v)), v.values, color=colors)
        ax.set_yticks(np.arange(len(v)), v.index, fontsize=11)
        span = max(np.abs(v.values).max(), 1e-9)
        for i, (n, val) in enumerate(v.items()):
            txt = fmt_metric(m, val * scale).replace(" M²", "").replace(" M", "")
            ax.text(val + (0.015 * span if val >= 0 else -0.015 * span), i, txt, va="center",
                    ha="left" if val >= 0 else "right", fontsize=10.5,
                    fontweight="bold" if n == best else "normal")
        lo = min(0, v.min()) - (0.3 * span if v.min() < 0 else 0)
        ax.set_xlim(lo, max(0, v.max()) + 0.2 * span)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.axvline(0, color=PALETTE["ink"], lw=0.8)
        unit = {"MAE": "millions", "RMSE": "millions", "MSE": "millions²", "MAPE": "", "R2": ""}[m]
        if m == "MAPE":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f} %"))
        ax.set_xlabel(unit)
        arrow_text = "↑ higher is better" if higher_better else "↓ lower is better"
        ax.set_title(f"{LABEL[m]}  ({arrow_text})", fontsize=15)
        ax.grid(axis="y", visible=False)
    leg = axes.flat[-1]
    leg.axis("off")
    for y, (color, txt) in zip([0.7, 0.55, 0.4], [(PALETTE["green"], "best model on that metric"),
                                                 ("#7c9cc4", "other models"),
                                                 ("#b8bec8", "baseline (predict the mean)")]):
        leg.add_patch(plt.Rectangle((0.08, y - 0.04), 0.1, 0.08, color=color, transform=leg.transAxes))
        leg.text(0.24, y, txt, va="center", fontsize=14, transform=leg.transAxes)
    leg.text(0.08, 0.2, "5-fold cross-validation,\ntraining houses only.", fontsize=12,
             color=PALETTE["grey"], transform=leg.transAxes)
    fig.suptitle("All models, all metrics (cross-validation)", fontsize=19, fontweight="bold")
    fig.tight_layout()
    return fig


def highlight_best(table: pd.DataFrame):
    """Formatted Styler of the metrics table with the best value of each column marked (★ + green)."""
    cols = list(METRICS)
    t = table[cols].astype(float)
    text = pd.DataFrame(index=t.index)
    for m in cols:
        best = _best(t[m], METRICS[m][1])
        text[f"{LABEL[m]} {METRICS[m][0]}"] = [fmt_metric(m, v) + (" ★" if n == best else "")
                                                  for n, v in t[m].items()]

    def _color(col):
        return ["background-color:#d3f2e3;color:#0b3d2a;font-weight:bold" if "★" in str(v) else "" for v in col]

    return text.style.apply(_color)


def plot_validation_vs_test(table: pd.DataFrame, metrics=("MAE", "MAPE", "R2")) -> Figure:
    """Bars per metric: rows of ``table`` are 'validation', 'test', 'baseline (test)' …"""
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
    colors = [PALETTE["blue"], PALETTE["yellow"], "#b8bec8", PALETTE["violet"]]
    for ax, m in zip(np.atleast_1d(axes), metrics):
        scale = {"MAE": 1e6, "RMSE": 1e6, "MSE": 1e12}.get(m, 1)
        vals = table[m].astype(float) / scale
        ax.bar(np.arange(len(vals)), vals.values, color=colors[:len(vals)], width=0.7)
        for i, v in enumerate(vals.values):
            ax.text(i, v, fmt_metric(m, v * scale).replace(" M²", "").replace(" M", ""), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=13, fontweight="bold")
        ax.set_xticks(np.arange(len(vals)), [n.replace(" (", "\n(") for n in vals.index], fontsize=11)
        ax.set_ylim(min(0, vals.min() * 1.25), max(0, vals.max()) * 1.2)
        arrow = "↑ higher is better" if METRICS[m][1] else "↓ lower is better"
        ax.set_title(f"{LABEL[m]}  ({arrow})", fontsize=14)
        if m == "MAPE":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:.0f} %"))
        ax.axhline(0, color=PALETTE["ink"], lw=0.8)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_toy_metrics(actual, predicted, metrics: dict, title: str = "5 made-up houses") -> Figure:
    """Small example of the metrics section: points + bars of MAE and RMSE."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(1, len(actual) + 1)
    ax = axes[0]
    ax.vlines(x, actual, predicted, color=PALETTE["red"], lw=2, label="error")
    ax.scatter(x, actual, s=90, color=PALETTE["blue"], zorder=3, label="actual")
    ax.scatter(x, predicted, s=90, color=PALETTE["yellow"], edgecolor=PALETTE["ink"], zorder=3, label="predicted")
    ax.set_xticks(x, [f"house {i}" for i in x])
    ax.set_ylabel("price (millions)")
    ax.set_ylim(0, max(actual.max(), predicted.max()) + 1.5)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title(title)
    ax = axes[1]
    names = ["MAE", "RMSE"]
    values = [metrics["MAE"], metrics["RMSE"]]
    ax.bar(names, values, color=[PALETTE["blue"], PALETTE["violet"]], width=0.55)
    for i, v in enumerate(values):
        ax.text(i, v + 0.03, f"{v:.2f} M", ha="center", fontweight="bold")
    ax.set_ylim(0, max(2.2, max(values) * 1.25))
    ax.set_title(f"MAPE = {fmt_pct(metrics['MAPE'])}   ·   R² = {fmt_r2(metrics['R2'], 2)}")
    ax.set_ylabel("millions")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Interactivity
# ---------------------------------------------------------------------------


def link_controls(draw: Callable, columns: int = 4, **controls):
    """Show ``ipywidgets`` controls and the result of ``draw(**values)``.

    The first result is displayed as a normal output (so it stays visible in the saved notebook
    and on GitHub); every time a control changes, that same output is replaced in place
    (``display_id``). ``draw`` returns a matplotlib Figure or anything ``display`` can show.
    """
    import ipywidgets as w
    from IPython.display import display

    def _show(handle=None):
        obj = draw(**{k: c.value for k, c in controls.items()})
        if handle is None:
            handle = display(obj, display_id=True)
        else:
            handle.update(obj)
        if isinstance(obj, Figure):
            plt.close(obj)
        return handle

    box = w.GridBox(list(controls.values()),
                      layout=w.Layout(grid_template_columns=f"repeat({columns}, max-content)", grid_gap="4px 18px"))
    display(box)
    handle = _show()
    for c in controls.values():
        c.observe(lambda _change: _show(handle), names="value")
    return box
