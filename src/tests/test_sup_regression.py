"""Tests for src/sup_regression.py (notebook 01). Run: ``uv run pytest -q src/tests/test_sup_regression.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import sup_regression as sr


def _houses() -> pd.DataFrame:
    return pd.DataFrame({
        "area": [2000, 4000, 6000, 8000],
        "bedrooms": [2, 2, 3, 4],
        "bathrooms": [1, 1, 2, 2],
        "stories": [1, 2, 2, 3],
        "parking": [0, 1, 1, 2],
        "main_road": ["yes", "yes", "no", "yes"],
        "guest_room": ["no", "yes", "no", "yes"],
        "basement": ["no", "yes", "yes", "yes"],
        "hot_water": ["no", "no", "no", "yes"],
        "air_conditioning": ["no", "yes", "no", "yes"],
        "preferred_area": ["no", "no", "yes", "yes"],
        "furnishing": ["furnished", "semi-furnished", "unfurnished", "furnished"],
    })


def test_new_features_values() -> None:
    new = tuple(sr.NEW_FEATURES)
    out = sr.NewFeatures(new=new).fit(_houses()).transform(_houses())
    assert list(out["n_extras"]) == [0, 3, 1, 4]
    assert list(out["rooms"]) == [3, 3, 5, 6]
    assert list(out["ac_x_area"]) == [0, 4000, 0, 8000]
    assert np.allclose(out["log_area"], np.log([2000, 4000, 6000, 8000]))
    assert list(out["area_per_bedroom"]) == [1000, 2000, 2000, 2000]


def test_big_house_learns_threshold_in_fit_only() -> None:
    train = _houses()
    t = sr.NewFeatures(new=("big_house",)).fit(train)
    assert t.big_threshold_ == pytest.approx(train["area"].quantile(0.75))
    new = _houses().assign(area=[100_000, 100, 100, 100])
    assert list(t.transform(new)["big_house"]) == [1, 0, 0, 0]  # threshold unchanged by new data


def test_feature_names_and_unknown_feature() -> None:
    t = sr.NewFeatures(new=("rooms",)).fit(_houses())
    assert list(t.get_feature_names_out())[-1] == "rooms"
    with pytest.raises(ValueError):
        sr.NewFeatures(new=("does_not_exist",)).fit(_houses())


def test_formatting() -> None:
    assert sr.fmt_m(4_766_729) == "4.77 M"
    assert sr.fmt_pct(0.1543) == "15.4 %"


def test_tree_drawing_runs() -> None:
    from sklearn.tree import DecisionTreeRegressor

    X = np.array([[1, 0], [2, 1], [3, 0], [4, 1]], dtype=float)
    tree = DecisionTreeRegressor(max_depth=1).fit(X, np.log([2e6, 3e6, 5e6, 6e6]))
    ax = sr.draw_tree(tree, ["area", "air_conditioning_yes"])
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "houses" in texts and "price" in texts and "True" not in texts


def _results() -> pd.DataFrame:
    return pd.DataFrame({
        "MAE": [1.3e6, 0.7e6, 0.9e6], "MSE": [3.2e12, 1.0e12, 1.5e12], "RMSE": [1.78e6, 1.0e6, 1.22e6],
        "MAPE": [0.29, 0.153, 0.19], "R2": [-0.05, 0.67, 0.50],
    }, index=["Baseline (mean)", "Ridge", "Tree"])


def test_metric_table_and_readings() -> None:
    t = _results()
    tab = sr.metrics_table(t.loc["Ridge"].to_dict(), t.loc["Baseline (mean)"].to_dict())
    assert list(tab.index) == ["MAE ↓", "MSE ↓", "RMSE ↓", "MAPE ↓", "R² ↑"]
    assert tab.loc["MAE ↓", "value"] == "0.70 M" and tab.loc["MSE ↓", "baseline"] == "3.20 M²"
    assert "67 %" in tab.loc["R² ↑", "reading"]
    assert "explains nothing" in sr.reading("R2", -0.05)
    assert sr.fmt_metric("MAPE", 0.153) == "15.3 %"


def test_best_marking_respects_direction() -> None:
    styler = sr.highlight_best(_results())
    text = styler.data
    assert text.loc["Ridge", "MAE ↓"].endswith("★")      # smaller is better
    assert text.loc["Ridge", "R² ↑"].endswith("★")       # larger is better
    assert not text.loc["Baseline (mean)", "MAE ↓"].endswith("★")


def test_summary_figures_run() -> None:
    t = _results()
    fig = sr.plot_metrics_panel(t)
    assert len(fig.axes) == 6
    fig2 = sr.plot_validation_vs_test(t)
    assert len(fig2.axes) == 3  # default: MAE, MAPE and R²


def test_show_metrics_runs() -> None:
    y = np.array([3e6, 4e6, 5e6, 6e6])
    row = {"MAE": 0.5e6, "MSE": 0.3e12, "RMSE": 0.55e6, "MAPE": 0.12, "R2": 0.7}
    base = {"MAE": 1.0e6, "MSE": 1.2e12, "RMSE": 1.1e6, "MAPE": 0.25, "R2": -0.01}
    results = {"Model": row, "Baseline (mean)": base}
    preds = {"Model": y * 1.05, "Baseline (mean)": np.full(4, 4.5e6)}
    sr.show_metrics("Model", results, preds, y)
    sr.show_metrics("Baseline (mean)", results, preds, y)


def test_model_visuals_run() -> None:
    """The «seeing what each model does» charts draw without errors."""
    rng = np.random.default_rng(0)
    area = rng.uniform(2000, 9000, 60)
    price = 2e6 + 450 * area + rng.normal(0, 4e5, 60)
    assert len(sr.plot_one_feature_line(area, price).axes) == 1
    receipt = sr.plot_price_receipt(4.7e6, pd.Series({"2 bathrooms": 0.8e6, "no air conditioning": -0.3e6}),
                                    actual=5.0e6)
    assert len(receipt.axes) == 1
    neighbours = sr.plot_neighbours(area, price, 5000, area[:7], price[:7], float(price[:7].mean()), actual=5e6)
    assert len(neighbours.axes) == 1
    assert len(sr.plot_forest_votes(price[:30], float(price[:30].mean()), actual=5e6).axes) == 1
    plt.close("all")
