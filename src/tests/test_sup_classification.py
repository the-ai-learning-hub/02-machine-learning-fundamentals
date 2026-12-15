"""Tests for the notebook 02 module (Titanic). Run: ``uv run pytest -q src/tests/test_sup_classification.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

import src.sup_classification as sc  # noqa: E402


def _toy() -> pd.DataFrame:
    rows = [
        ("Braund, Mr. Owen Harris", "male", 22.0, 1, 0, 7.25, np.nan, "S", 0, 3),
        ("Cumings, Mrs. John Bradley", "female", 38.0, 1, 0, 71.28, "C85", "C", 1, 1),
        ("Heikkinen, Miss. Laina", "female", np.nan, 0, 0, 7.92, np.nan, "S", 1, 3),
        ("Palsson, Master. Gosta Leonard", "male", 2.0, 3, 1, 21.07, np.nan, "S", 0, 3),
        ("Rothes, the Countess. of", "female", 33.0, 0, 0, 86.5, "B77", np.nan, 1, 1),
        ("Aubart, Mme. Leontine Pauline", "female", 24.0, 0, 0, 69.3, "B35", "C", 1, 1),
        ("Allen, Mr. William Henry", "male", np.nan, 0, 0, 8.05, np.nan, "S", 0, 3),
        ("Moran, Mr. James", "male", 40.0, 0, 0, 8.46, np.nan, "Q", 0, 3),
    ]
    cols = ["Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked", "Survived", "Pclass"]
    df = pd.DataFrame(rows, columns=cols)
    df["PassengerId"] = range(1, len(df) + 1)
    df["Ticket"] = "X"
    return df


def test_extract_title_groups_rare_and_french_titles() -> None:
    titles = sc.extract_title(_toy()["Name"]).tolist()
    assert titles == ["Mr", "Mrs", "Miss", "Master", "Rare", "Mrs", "Mr", "Mr"]


def test_add_features_is_row_wise() -> None:
    out = sc.add_features(_toy())
    assert out.loc[3, "FamilySize"] == 5 and out.loc[3, "IsAlone"] == 0
    assert out.loc[2, "IsAlone"] == 1 and out.loc[0, "IsAlone"] == 0 and out.loc[1, "HasCabin"] == 1 and out.loc[0, "HasCabin"] == 0
    assert out.loc[1, "Deck"] == "C" and out.loc[0, "Deck"] == "no cabin"
    assert np.isclose(out.loc[3, "FarePerPerson"], 21.07 / 5)


def test_age_imputer_learns_only_from_fit_data() -> None:
    train = sc.add_features(_toy())
    imp = sc.AgeByTitleImputer().fit(train)
    assert imp.medians_["Mr"] == 31.0  # median of 22 and 40 (NaN do not count)
    new = sc.add_features(sc.make_passenger("Mr (adult man)", age=np.nan))
    assert imp.transform(new)["Age"].iloc[0] == 31.0
    assert imp.transform(train)["AgeGroup"].notna().all()


def test_preprocessor_and_pipeline_end_to_end() -> None:
    df = _toy()
    X, y = df.drop(columns="Survived"), df["Survived"]
    prep = sc.make_preprocessor()
    Z = prep.fit_transform(X)
    assert Z.shape[0] == len(X) and not np.isnan(Z).any()
    assert len(sc.feature_names(prep)) == Z.shape[1]
    model = make_pipeline(sc.make_preprocessor(), LogisticRegression()).fit(X, y)
    p = model.predict_proba(sc.make_passenger("Master (boy)", pclass=1, age=4, parents_children=2))[0, 1]
    assert 0 <= p <= 1


def test_threshold_metrics() -> None:
    y = np.array([0, 0, 1, 1])
    m = sc.threshold_metrics(y, np.array([0.1, 0.6, 0.4, 0.9]), 0.5)
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5 and m["specificity"] == 0.5


def test_classification_metrics_and_readings() -> None:
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.8, 0.4])
    m = sc.classification_metrics(y, p, 0.5)
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (2, 1, 1, 1)
    assert m["accuracy"] == 0.6 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert set(sc.METRICS) <= set(m) and 0 <= m["roc_auc"] <= 1
    r = sc.metric_readings(m, float(y.mean()))
    assert set(r) == set(sc.METRICS) and "3 of 5" in r["accuracy"]
    # model that never says «survives»: no division by zero
    m0 = sc.classification_metrics(y, np.full(5, 0.4), 0.5)
    assert m0["precision"] == 0 and "never" in sc.metric_readings(m0, 0.4)["precision"]


def test_metric_figures() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 80)
    p = np.clip(y * 0.4 + rng.random(80) * 0.6, 0.01, 0.99)
    m = sc.show_metrics("test", y, p)
    assert 0 <= m["f1"] <= 1
    table = pd.DataFrame({"A": sc.classification_metrics(y, p), "B": sc.classification_metrics(y, p * 0.9),
                          "Baseline": sc.classification_metrics(y, np.full(80, y.mean()))}).T[list(sc.METRICS)]
    fig = sc.plot_metric_panels(table)
    assert len([a for a in fig.axes if a.has_data()]) == 6
    html = sc.highlight_best(table).to_html()
    assert "Log loss ↓" in html and "#d9f2e6" in html
    comp = pd.DataFrame({"validation": [0.8, 0.7], "test": [0.75, 0.72]}, index=["accuracy", "F1"])
    sc.plot_val_vs_test(comp)
    plt.close("all")


def test_plots_return_figures() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    p = np.clip(y * 0.5 + rng.random(60) * 0.5, 0, 1)
    fig = sc.plot_threshold_view(y, p, 0.4)
    assert len(fig.axes) == 4
    sc.plot_roc_pr({"a": p}, y)
    sc.plot_survival_gauge(0.3, threshold=0.4)
    plt.close("all")
