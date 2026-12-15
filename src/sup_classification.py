"""Helpers for notebook 02 · Titanic classification (Lesson 02).

The long pieces live here (plots, widgets) together with the reusable transformations
(so the model saved with ``joblib`` works outside the notebook).
The main ML logic (split, train, predict, measure) stays visible in the notebook.

Contents
--------
add_features         new columns without learning anything from the data (title, family, cabin…)
AgeByTitleImputer    fills in the age with the median of the title, learned ONLY on the training set
make_preprocessor    the full preparation pipeline (features → age → numbers)
make_passenger       builds a «passenger» row from simple choices (widget)
classification_metrics  every metric of a model from its probabilities
show_metrics         metrics table with a «reading» + confusion matrix of one model
plot_metric_panels   final bar plot: one panel per metric, all models
plot_*               plots used in the notebook
live_view            links widgets to a plot that updates in place
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.style import PALETTE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET = "Survived"
CLASS_NAMES = ["Did not survive", "Survived"]  # index 0 and 1, the same order as y
COLORS = {0: PALETTE["red"], 1: PALETTE["green"]}

#: rare titles (few cases) grouped together; Mlle/Ms = Miss, Mme = Mrs (French)
TITLE_MAP = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
             "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
TITLE_ORDER = ["Mr", "Mrs", "Miss", "Master", "Rare"]

AGE_BINS = [0, 12, 18, 30, 45, 60, 120]
AGE_LABELS = ["0-12", "13-18", "19-30", "31-45", "46-60", "60+"]

#: columns the model uses (the rest of the table is ignored)
NUM_COLS = ["Age", "FamilySize", "Pclass"]
FARE_COLS = ["FarePerPerson"]
BIN_COLS = ["IsAlone", "HasCabin"]
CAT_COLS = ["Sex", "Title", "Embarked", "AgeGroup"]

#: readable names to show in the plots
NICE_NAMES = {
    "Age": "age", "FamilySize": "family size", "Pclass": "class",
    "FarePerPerson": "fare per person (log)", "IsAlone": "travels alone",
    "HasCabin": "has a cabin", "Sex": "sex", "Title": "title",
    "Embarked": "port", "AgeGroup": "age group",
}


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def extract_title(names: pd.Series) -> pd.Series:
    """«Braund, Mr. Owen Harris» → «Mr». Infrequent titles become «Rare»."""
    raw = names.astype("string").str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    return raw.map(TITLE_MAP).fillna("Rare")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add new columns, row by row (it learns nothing from the other passengers).

    That is why it can run before or after the train/test split without *data leakage*.
    """
    out = df.copy()
    out["Title"] = extract_title(out["Name"])
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1          # the passenger + family on board
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    out["Deck"] = out["Cabin"].astype("string").str[0].fillna("no cabin")  # A, B, C… = deck
    out["FarePerPerson"] = out["Fare"] / out["FamilySize"]        # approximation: 1 ticket per family
    return out


def age_group(age: pd.Series) -> pd.Series:
    """Age → age group (text)."""
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=True).astype(object)


class AgeByTitleImputer(BaseEstimator, TransformerMixin):
    """Fill in the missing age with the median of the title (Mr, Mrs, Miss, Master…).

    ``fit`` learns the medians ONLY from the data it receives (the training set);
    ``transform`` applies them to any table and creates the age group.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = X.groupby("Title")["Age"].median().to_dict()
        self.global_median_ = float(X["Age"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        fill = out["Title"].map(self.medians_).fillna(self.global_median_)
        out["Age"] = out["Age"].fillna(fill)
        out["AgeGroup"] = age_group(out["Age"])
        return out


def make_preprocessor() -> Pipeline:
    """Preparation pipeline: new features → age → numbers ready for the model."""
    columns = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUM_COLS),
            ("fare", Pipeline([("impute", SimpleImputer(strategy="median")),
                                 ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                 ("scale", StandardScaler())]), FARE_COLS),
            ("bin", "passthrough", BIN_COLS),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             CAT_COLS),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("age", AgeByTitleImputer()),
        ("columns", columns),
    ])


def feature_names(preprocessor: Pipeline) -> list[str]:
    """Names of the columns that come out of the preprocessing (after one-hot)."""
    return list(preprocessor.named_steps["columns"].get_feature_names_out())


# ---------------------------------------------------------------------------
# A «made-up» passenger (for the «what if it were you?» widget)
# ---------------------------------------------------------------------------
TITLE_CHOICES = {
    "Mr (adult man)": ("Mr", "male"),
    "Mrs (married woman)": ("Mrs", "female"),
    "Miss (unmarried woman or girl)": ("Miss", "female"),
    "Master (boy)": ("Master", "male"),
}
PORTS = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}


def make_passenger(title_choice: str = "Mr (adult man)", pclass: int = 3, age: float = 30,
                   siblings_spouses: int = 0, parents_children: int = 0, fare: float = 8.0,
                   port: str = "Southampton", cabin: bool = False) -> pd.DataFrame:
    """One row with the SAME columns as the original file, ready for ``model.predict_proba``."""
    title, sex = TITLE_CHOICES[title_choice]
    return pd.DataFrame([{
        "PassengerId": 0, "Pclass": int(pclass), "Name": f"Example, {title}. Student",
        "Sex": sex, "Age": float(age), "SibSp": int(siblings_spouses), "Parch": int(parents_children),
        "Ticket": "0", "Fare": float(fare), "Cabin": "C1" if cabin else np.nan,
        "Embarked": PORTS[port],
    }])


# ---------------------------------------------------------------------------
# Exploration plots
# ---------------------------------------------------------------------------
def plot_survival_rate(df: pd.DataFrame, col: str, ax=None, order=None, title: str | None = None,
                       xlabel: str | None = None, overall: float | None = None):
    """Bars with the survival rate per category (+ number of passengers on top)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    stats = df.groupby(col, observed=True)[TARGET].agg(["mean", "size"])
    if order is not None:
        stats = stats.reindex([o for o in order if o in stats.index])
    labels = [str(i) for i in stats.index]
    colors = [PALETTE["green"] if m >= 0.5 else PALETTE["red"] for m in stats["mean"]]
    bars = ax.bar(labels, stats["mean"] * 100, color=colors, alpha=0.85)
    for bar, (m, n) in zip(bars, stats.itertuples(index=False)):
        ax.text(bar.get_x() + bar.get_width() / 2, m * 100 + 2, f"{m:.0%}\n(n={n})",
                ha="center", va="bottom", fontsize=9)
    if overall is not None:
        ax.axhline(overall * 100, color=PALETTE["grey"], ls="--", lw=1.2)
        ax.text(-0.45, 108, f"- - average {overall:.0%}", ha="left", va="center", fontsize=9,
                color=PALETTE["grey"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("% who survived")
    ax.set_xlabel(xlabel or NICE_NAMES.get(col, col))
    ax.set_title(title or f"Survival by {NICE_NAMES.get(col, col)}")
    return ax


def plot_age_by_survival(df: pd.DataFrame, ax=None):
    """Overlapping age histograms: who survived vs who did not."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.5))
    bins = np.arange(0, 85, 5)
    for k in (0, 1):
        ax.hist(df.loc[df[TARGET] == k, "Age"].dropna(), bins=bins, alpha=0.55,
                color=COLORS[k], label=CLASS_NAMES[k], edgecolor="white")
    ax.set_xlabel("age (years)")
    ax.set_ylabel("number of passengers")
    ax.set_title("Age of those who survived and those who did not")
    ax.legend()
    return ax


def plot_corr_with_target(corr: pd.Series, ax=None):
    """Horizontal bars with the correlation of each column with «survived»."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    corr = corr.sort_values()
    colors = [PALETTE["green"] if v > 0 else PALETTE["red"] for v in corr]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    for i, v in enumerate(corr.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    lim = max(0.65, corr.abs().max() + 0.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("correlation with «survived» (Pearson)")
    ax.set_title("What goes together with surviving? (training only)")
    return ax


# ---------------------------------------------------------------------------
# Model plots
# ---------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, ax=None, title: str = "Confusion matrix"):
    """Confusion matrix with TN/FP/FN/TP written in. Rows = actual, columns = predicted.

    Fixed order [0, 1] (= CLASS_NAMES), so the labels always match.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    names = np.array([["TN · true negative", "FP · false positive"],
                      ["FN · false negative", "TP · true positive"]])
    good = np.array([[True, False], [False, True]])
    ax.imshow(np.where(good, 1, 0), cmap=plt.matplotlib.colors.ListedColormap(["#fde2e2", "#d9f2e6"]),
              vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i - 0.12, f"{cm[i, j]}", ha="center", va="center", fontsize=20, weight="bold",
                    color=PALETTE["ink"])
            ax.text(j, i + 0.22, names[i, j], ha="center", va="center", fontsize=8.5,
                    color=PALETTE["grey"])
    ax.set_xticks([0, 1], ["says: does not survive", "says: survives"])
    ax.set_yticks([0, 1], ["actual: did not\nsurvive", "actual:\nsurvived"])
    ax.set_title(title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def curves(y_true, proba) -> dict:
    """Points of the ROC and precision-recall curves + the areas (AUC and AP)."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)
    return {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr), "precision": prec, "recall": rec,
            "ap": average_precision_score(y_true, proba), "base": float(np.mean(y_true))}


def plot_roc_pr(probas: Mapping[str, np.ndarray], y_true, axes=None, highlight: str | None = None,
                colors: Mapping[str, str] | None = None):
    """ROC (left) and precision-recall (right) curves of several models."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_roc, ax_pr = axes
    for i, (name, p) in enumerate(probas.items()):
        c = curves(y_true, p)
        color = (colors or {}).get(name, plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 8])
        lw, alpha = (3, 1) if (highlight is None or name == highlight) else (1.3, 0.45)
        ax_roc.plot(c["fpr"], c["tpr"], color=color, lw=lw, alpha=alpha, label=f"{name} (AUC {c['auc']:.2f})")
        ax_pr.step(c["recall"], c["precision"], where="post", color=color, lw=lw, alpha=alpha,
                   label=f"{name} (AP {c['ap']:.2f})")
    base = float(np.mean(y_true))
    ax_roc.plot([0, 1], [0, 1], ls="--", color=PALETTE["grey"], lw=1, label="random (0.50)")
    ax_pr.axhline(base, ls="--", color=PALETTE["grey"], lw=1, label=f"random ({base:.2f})")
    ax_roc.set(xlabel="FPR: deaths called survivors →", ylabel="TPR (recall): survivors caught →",
               title="ROC curve", xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.set(xlabel="recall: survivors caught →", ylabel="precision: correct «survives» →",
              title="Precision-recall curve", xlim=(0, 1), ylim=(0, 1.02))
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_pr.legend(fontsize=8, loc="lower left")
    return axes


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    """Matrix and metrics for a chosen threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "pred": pred,
            "accuracy": (tp + tn) / len(y_true), "precision": prec, "recall": rec,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def plot_threshold_view(y_true, proba, threshold: float = 0.5, name: str = "model"):
    """Slider figure: probabilities + threshold | matrix | metrics | point on the PR curve."""
    y_true = np.asarray(y_true)
    m = threshold_metrics(y_true, proba, threshold)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    # 1) the probability of each passenger, by actual class
    bins = np.linspace(0, 1, 26)
    for k in (0, 1):
        axes[0].hist(np.asarray(proba)[y_true == k], bins=bins, alpha=0.55, color=COLORS[k],
                     label=f"actual: {CLASS_NAMES[k].lower()}", edgecolor="white")
    axes[0].axvline(threshold, color=PALETTE["ink"], lw=2.5, label=f"threshold {threshold:.2f}")
    axes[0].set(xlabel="probability of surviving given by the model", ylabel="number of passengers",
                title=f"{name} · threshold {threshold:.2f}\nright of the black line → «survives»")
    axes[0].legend(fontsize=8, loc="upper right")
    # 2) matrix
    plot_confusion(y_true, m["pred"], ax=axes[1], title="Confusion matrix")
    # 3) metrics
    keys = ["accuracy", "precision", "recall", "specificity", "f1"]
    labels = ["accuracy", "precision", "recall", "specificity", "F1"]
    vals = [m[k] for k in keys]
    cols = [PALETTE[c] for c in ("blue", "violet", "teal", "yellow", "pink")]
    axes[2].barh(labels[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        axes[2].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10)
    axes[2].set(xlim=(0, 1.15), title="Metrics")
    # 4) PR curve with the current point
    c = curves(y_true, proba)
    axes[3].step(c["recall"], c["precision"], where="post", color=PALETTE["blue"])
    axes[3].plot(m["recall"], m["precision"], "o", ms=12, color=PALETTE["yellow"], mec=PALETTE["ink"])
    axes[3].set(xlabel="recall", ylabel="precision", xlim=(0, 1.02), ylim=(0, 1.02),
                title=f"PR curve (AP {c['ap']:.2f})")
    fig.tight_layout()
    return fig


def plot_model_comparison(results: pd.DataFrame, metrics=("accuracy", "precision", "recall", "f1", "roc_auc"),
                          ax=None, baseline: str | None = None):
    """Grouped bars: one colour per metric, one group per model (sorted by the last metric)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 5))
    res = results.sort_values(metrics[-1])
    x = np.arange(len(res))
    w = 0.8 / len(metrics)
    cols = [PALETTE[c] for c in ("blue", "violet", "teal", "pink", "yellow", "green")]
    for i, met in enumerate(metrics):
        ax.bar(x + i * w - 0.4 + w / 2, res[met], width=w, label=met, color=cols[i % len(cols)])
    ax.set_xticks(x, res.index, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("cross-validation average")
    ax.legend(ncol=len(metrics), loc="upper left", fontsize=9)
    if baseline is not None and baseline in res.index:
        ax.axhline(res.loc[baseline, "accuracy"], color=PALETTE["grey"], ls=":", lw=1.2)
    ax.set_title("Model comparison (5 folds, training only)")
    return ax


def plot_sigmoid(z, proba, y, ax=None):
    """Logistic regression: score z → probability (S curve) with the passengers on top."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.8))
    z, proba, y = map(np.asarray, (z, proba, y))
    order = np.argsort(z)
    ax.plot(z[order], proba[order], color=PALETTE["ink"], lw=3, label="model probability")
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 0.025, len(y))
    for k in (0, 1):
        ax.scatter(z[y == k], k + jitter[y == k] * (1 if k == 0 else -1) + (0.04 if k == 0 else -0.04),
                   s=18, alpha=0.5, color=COLORS[k], label=f"actual: {CLASS_NAMES[k].lower()}")
    ax.axhline(0.5, ls="--", color=PALETTE["grey"], lw=1)
    ax.axvline(0, ls=":", color=PALETTE["grey"], lw=1)
    ax.set(xlabel="score z = weighted sum of the features", ylabel="probability of surviving",
           title="Logistic regression: from score to probability")
    ax.legend(loc="center left", fontsize=9)
    return ax


def plot_coefficients(names, coefs, ax=None, top: int = 14):
    """Logistic regression weights: green pushes towards «survives», red towards «does not»."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5.5))
    s = pd.Series(coefs, index=names)
    s = s.reindex(s.abs().sort_values(ascending=False).index[:top]).sort_values()
    ax.barh(s.index, s.values, color=[PALETTE["green"] if v > 0 else PALETTE["red"] for v in s])
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set(xlabel="weight (w)", title="Logistic regression: the weight of each feature")
    return ax


def plot_importances(names, values, ax=None, top: int = 12, title: str = "Feature importance",
                     color: str | None = None):
    """Horizontal bars of the most important features."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    s = pd.Series(values, index=names).sort_values().tail(top)
    ax.barh(s.index, s.values, color=color or PALETTE["blue"])
    ax.set(xlabel="importance", title=title)
    return ax


def plot_svm_2d(model, X2: np.ndarray, y, ax=None, xlabel: str = "", ylabel: str = ""):
    """SVM with 2 columns: boundary (solid line), margins (dashed) and support vectors (○)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5.5))
    y = np.asarray(y)
    pad = 0.4
    xx, yy = np.meshgrid(np.linspace(X2[:, 0].min() - pad, X2[:, 0].max() + pad, 250),
                         np.linspace(X2[:, 1].min() - pad, X2[:, 1].max() + pad, 250))
    zz = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz > 0, levels=[-0.5, 0.5, 1.5], colors=["#fde2e2", "#d9f2e6"], alpha=0.8)
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors=PALETTE["ink"], linestyles=["--", "-", "--"],
               linewidths=[1, 2, 1])
    for k in (0, 1):
        ax.scatter(X2[y == k, 0], X2[y == k, 1], s=16, alpha=0.6, color=COLORS[k],
                   label=CLASS_NAMES[k].lower())
    sv = model.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=55, facecolors="none", edgecolors=PALETTE["ink"], lw=0.7,
               alpha=0.5, label=f"support vectors ({len(sv)})")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=8, loc="upper right")
    return ax


def plot_survival_gauge(proba: float, title: str = "", ax=None, threshold: float = 0.5):
    """Horizontal 0-100 % bar with the probability of surviving and the decision threshold."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 1.6))
    color = PALETTE["green"] if proba >= threshold else PALETTE["red"]
    ax.barh([0], [1], color="#eef1f5", height=0.6)
    ax.barh([0], [proba], color=color, height=0.6)
    ax.axvline(threshold, color=PALETTE["ink"], ls="--", lw=1.5)
    ax.text(threshold, 0.42, f" threshold {threshold:.0%}", fontsize=9, color=PALETTE["ink"], va="bottom")
    ax.text(min(proba + 0.02, 0.8), 0, f"{proba:.0%}", va="center", fontsize=18, weight="bold",
            color=PALETTE["ink"])
    ax.set(xlim=(0, 1), ylim=(-0.45, 0.7), yticks=[], title=title)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(False)
    return ax


# ---------------------------------------------------------------------------
# Metrics of each model and final comparison
# ---------------------------------------------------------------------------
#: metrics shown, in the order of the slides: (name on screen, higher is better?)
METRICS = {
    "accuracy": ("Accuracy", True),
    "precision": ("Precision", True),
    "recall": ("Recall", True),
    "f1": ("F1", True),
    "roc_auc": ("ROC-AUC", True),
    "ap": ("AP (PR area)", True),
    "log_loss": ("Log loss", False),
}
NEUTRAL = "#9fb3c8"   # colour of the «normal» bars in the final bar plot


def _fmt(x: float, d: int = 2) -> str:
    """0.833 → «0.83»."""
    return f"{x:.{d}f}"


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Every metric of a model from the probabilities of «survived».

    The decision metrics (accuracy, precision, recall, F1) use the ``threshold``;
    ROC-AUC, AP and log loss use the probabilities directly.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    m = threshold_metrics(y_true, proba, threshold)
    return {
        "accuracy": float(accuracy_score(y_true, m["pred"])),
        "precision": float(m["precision"]), "recall": float(m["recall"]), "f1": float(m["f1"]),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "ap": float(average_precision_score(y_true, proba)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1])),
        "TN": int(m["TN"]), "FP": int(m["FP"]), "FN": int(m["FN"]), "TP": int(m["TP"]),
    }


def metric_readings(m: dict, base_rate: float) -> dict:
    """One simple sentence per metric (used in the ``show_metrics`` table)."""
    tp, tn, fp, fn = m["TP"], m["TN"], m["FP"], m["FN"]
    n, said_yes, real_yes = tp + tn + fp + fn, tp + fp, tp + fn
    prec = (f"of the {said_yes} times it says «survives», {tp} are right (~{round(m['precision'] * 10)} in 10)"
            if said_yes else "never says «survives»: there is nothing to measure")
    return {
        "accuracy": f"gets {tp + tn} of {n} passengers right ({m['accuracy'] * 100:.0f} %)",
        "precision": prec,
        "recall": f"finds {tp} of the {real_yes} actual survivors ({m['recall'] * 100:.0f} %)",
        "f1": "only high if precision AND recall are both high" if m["f1"] else "zero: one of the two fails",
        "roc_auc": (f"in a random pair, gives the survivor the higher prob. {m['roc_auc'] * 100:.0f} % of the time"
                    " (0.5 = random)"),
        "ap": f"quality of the PR curve (random would be {_fmt(base_rate)})",
        "log_loss": (f"punishes confident mistakes (0 = perfect; saying {base_rate * 100:.0f} % to everyone gives "
                     f"{_fmt(-(base_rate * np.log(base_rate) + (1 - base_rate) * np.log(1 - base_rate)))})"),
    }


def show_metrics(name: str, y_true, proba, threshold: float = 0.5, dpi: int = 80) -> dict:
    """📊 Metrics of one model: table (value, ↑/↓, reading) + confusion matrix.

    Uses the *out-of-fold* probabilities (each passenger predicted by a model that did not see them)
    and the 0.5 threshold. Shows the figure and returns the metrics dictionary.
    """
    y_true = np.asarray(y_true)
    m = classification_metrics(y_true, proba, threshold)
    readings = metric_readings(m, float(np.mean(y_true)))
    fig, (ax_t, ax_c) = plt.subplots(1, 2, figsize=(15, 3.9), dpi=dpi,
                                     gridspec_kw={"width_ratios": [2.5, 1]})
    ax_t.axis("off")
    ax_t.set_title(f"{name} · metrics (cross-validation, threshold {_fmt(threshold)})", loc="left")
    xs = [0.0, 0.17, 0.25, 0.36]
    for x, h in zip(xs, ["metric", "", "value", "reading"]):
        ax_t.text(x, 0.95, h, fontsize=10, weight="bold", color=PALETTE["grey"], transform=ax_t.transAxes)
    for i, (key, (label, higher)) in enumerate(METRICS.items()):
        y = 0.82 - i * 0.125
        if i % 2 == 0:
            ax_t.add_patch(plt.Rectangle((-0.01, y - 0.05), 1.01, 0.115, transform=ax_t.transAxes,
                                         color="#f1f4f8", zorder=0))
        ax_t.text(xs[0], y, label, fontsize=11.5, weight="bold", va="center", transform=ax_t.transAxes)
        ax_t.text(xs[1], y, "↑" if higher else "↓", fontsize=12, va="center", transform=ax_t.transAxes,
                  color=PALETTE["green"] if higher else PALETTE["red"])
        ax_t.text(xs[2], y, _fmt(m[key], 3), fontsize=11.5, va="center", transform=ax_t.transAxes,
                  family="monospace")
        ax_t.text(xs[3], y, readings[key], fontsize=10.5, va="center", transform=ax_t.transAxes)
    ax_t.text(0, -0.08, "↑ higher is better · ↓ lower is better", fontsize=9, color=PALETTE["grey"],
              transform=ax_t.transAxes)
    plot_confusion(y_true, (np.asarray(proba) >= threshold).astype(int), ax=ax_c,
                   title="Confusion matrix (out-of-fold)")
    fig.tight_layout()
    plt.show()
    return m


def plot_metric_panels(table: pd.DataFrame, metrics=("accuracy", "precision", "recall", "f1", "roc_auc", "ap"),
                       baseline: str | None = "Baseline", ncols: int = 3, dpi: int = 100):
    """Final bar plot: one panel per metric, horizontal bars from best (top) to worst.

    Green = best model on that metric, grey = baseline, the rest = neutral colour.
    """
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 0.42 * len(table) * nrows + 1.4 * nrows),
                             dpi=dpi, squeeze=False)
    for ax, key in zip(axes.ravel(), metrics):
        label, higher = METRICS.get(key, (key, True))
        s = table[key].sort_values(ascending=not higher)          # best first
        candidates = s.drop(baseline) if baseline in s.index else s
        # the best one(s): exact ties are all green
        best = set(candidates.index[np.isclose(candidates.values, candidates.iloc[0])])
        colors = [PALETTE["green"] if n in best else "#c4c9d0" if n == baseline else NEUTRAL for n in s.index]
        ypos = np.arange(len(s))[::-1]                            # the best goes on top
        ax.barh(ypos, s.values, color=colors, height=0.7)
        ax.set_yticks(ypos, s.index)
        top = float(np.nanmax(s.values))
        for name, yy, v in zip(s.index, ypos, s.values):
            ax.text(v + top * 0.01, yy, _fmt(v, 3), va="center", fontsize=10,
                    weight="bold" if name in best else "normal")
        ax.set_xlim(0, top * 1.18)
        ax.set_title(f"{label}  ·  {'↑ higher is better' if higher else '↓ lower is better'}", fontsize=13)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=10.5)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    fig.suptitle("All models, all metrics (cross-validation on the training set) · "
                 "green = best · grey = baseline", fontsize=15, weight="bold")
    fig.tight_layout()
    return fig


def highlight_best(table: pd.DataFrame, baseline: str | None = "Baseline"):
    """Table with the best value of each column highlighted (ignores the baseline)."""
    def _col(s: pd.Series):
        higher = METRICS.get(s.name, (s.name, True))[1]
        pool = s.drop(baseline) if baseline in s.index else s
        best = pool.max() if higher else pool.min()
        return ["background-color:#d9f2e6;color:#0b3d2a;font-weight:bold" if (np.isclose(v, best) and n != baseline) else ""
                for n, v in s.items()]
    labels = [f"{METRICS[c][0]} {'↑' if METRICS[c][1] else '↓'}" if c in METRICS else c for c in table.columns]
    return table.style.apply(_col, axis=0).format("{:.3f}").relabel_index(labels, axis=1)


def plot_val_vs_test(comparison: pd.DataFrame, ax=None, title: str = "Cross-validation vs test"):
    """Side-by-side bars: each metric in cross-validation (training) and on the test set."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(comparison))
    cols = list(comparison.columns)
    w = 0.38
    for i, (c, color) in enumerate(zip(cols, [NEUTRAL, PALETTE["blue"]])):
        bars = ax.bar(x + (i - 0.5) * w, comparison[c], width=w, color=color, label=c)
        ax.bar_label(bars, labels=[_fmt(v) for v in comparison[c]], fontsize=9, padding=2)
    ax.set_xticks(x, comparison.index)
    ax.set_ylim(0, max(1.05, float(comparison.values.max()) * 1.12))
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    return ax


# ---------------------------------------------------------------------------
# Interactivity: a plot that updates in place (and stays saved in the notebook)
# ---------------------------------------------------------------------------
def live_view(render: Callable[..., plt.Figure], controls: Mapping, columns: int = 4):
    """Show the widgets and, below them, the figure from ``render(**values)``.

    The first figure is a normal cell output (it shows on GitHub/Colab without a kernel);
    when a widget changes, that same output is replaced (``display_id``), without duplicating plots.
    """
    import ipywidgets as widgets
    from IPython.display import display

    def values():
        return {k: w.value for k, w in controls.items()}

    items = list(controls.values())
    rows = [widgets.HBox(items[i:i + columns]) for i in range(0, len(items), columns)]
    display(widgets.VBox(rows))
    fig = render(**values())
    handle = display(fig, display_id=True)
    plt.close(fig)

    def update(_change=None):
        new = render(**values())
        handle.update(new)
        plt.close(new)

    for w in items:
        w.observe(update, names="value")
    return handle
