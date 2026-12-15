"""Cross-validation tests for Eco-Track."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from app.cross_validation import compute_regression_metrics, run_kfold_cv


@pytest.fixture()
def synthetic_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    y = X[:, 0] * 2 + X[:, 1] * 3 + rng.normal(0, 0.5, 200)
    return X, y


def test_run_kfold_cv_returns_metrics(synthetic_data):
    X, y = synthetic_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=3)
    assert "cv_r2_mean" in result
    assert "cv_mae_mean" in result


def test_run_kfold_cv_r2_positive(synthetic_data):
    X, y = synthetic_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=3)
    assert result["cv_r2_mean"] > 0.5


def test_run_kfold_cv_correct_folds(synthetic_data):
    X, y = synthetic_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=5)
    assert result["n_folds"] == 5


def test_compute_regression_metrics_keys():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
    result = compute_regression_metrics(y_true, y_pred)
    for key in ["r2", "mae", "rmse", "mape_pct"]:
        assert key in result


def test_compute_regression_metrics_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    result = compute_regression_metrics(y, y)
    assert result["r2"] == pytest.approx(1.0, abs=0.01)
    assert result["mae"] == pytest.approx(0.0, abs=0.01)


def test_compute_regression_metrics_empty():
    result = compute_regression_metrics(np.array([]), np.array([]))
    assert result == {}


@pytest.mark.parametrize("n_splits", [3, 5])
def test_kfold_cv_different_splits(synthetic_data, n_splits):
    X, y = synthetic_data
    result = run_kfold_cv(
        RandomForestRegressor(n_estimators=10, random_state=42), X, y, n_splits=n_splits
    )
    assert result["n_folds"] == n_splits
