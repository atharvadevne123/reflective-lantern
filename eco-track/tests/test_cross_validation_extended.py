"""Extended cross-validation and metrics tests for Eco-Track."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from app.cross_validation import compute_regression_metrics, run_kfold_cv


@pytest.fixture()
def simple_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, (100, 3))
    y = X[:, 0] * 2.0 + X[:, 1] * 0.5 + rng.normal(0, 0.5, 100)
    return X, y


def test_run_kfold_cv_returns_expected_keys(simple_data):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=3)
    for key in ["cv_r2_mean", "cv_mae_mean", "cv_rmse_mean", "n_folds"]:
        assert key in result


def test_run_kfold_cv_n_folds_matches_input(simple_data):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=4)
    assert result["n_folds"] == 4


def test_run_kfold_cv_r2_in_valid_range(simple_data):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=5)
    assert -1.0 <= result["cv_r2_mean"] <= 1.0


def test_run_kfold_cv_mae_non_negative(simple_data):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=5)
    assert result["cv_mae_mean"] >= 0.0


def test_run_kfold_cv_rmse_non_negative(simple_data):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=5)
    assert result["cv_rmse_mean"] >= 0.0


def test_compute_regression_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = compute_regression_metrics(y, y)
    assert result["r2"] == pytest.approx(1.0, abs=1e-6)
    assert result["mae"] == pytest.approx(0.0, abs=1e-6)
    assert result["rmse"] == pytest.approx(0.0, abs=1e-6)


def test_compute_regression_metrics_returns_all_keys():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.1, 2.9])
    result = compute_regression_metrics(y_true, y_pred)
    for key in ["r2", "mae", "rmse", "mape_pct"]:
        assert key in result


def test_compute_regression_metrics_empty_input():
    result = compute_regression_metrics(np.array([]), np.array([]))
    assert result == {}


def test_compute_regression_metrics_mape_non_negative():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([11.0, 19.0, 28.0])
    result = compute_regression_metrics(y_true, y_pred)
    assert result["mape_pct"] >= 0.0


@pytest.mark.parametrize("n_splits", [2, 3, 5])
def test_run_kfold_cv_different_splits(simple_data, n_splits: int):
    X, y = simple_data
    result = run_kfold_cv(LinearRegression(), X, y, n_splits=n_splits)
    assert result["n_folds"] == n_splits
    assert result["cv_r2_mean"] <= 1.0
