"""Cross-validation utilities and AUC-ROC metrics for Eco-Track."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)


def run_kfold_cv(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Run k-fold cross-validation and return aggregated regression metrics.

    Args:
        estimator: Unfitted sklearn-compatible regressor.
        X: Feature matrix.
        y: Target array.
        n_splits: Number of folds (default 5).
        seed: Random seed for reproducibility.

    Returns:
        Dict with mean and std of R², MAE, and RMSE across all folds.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    r2_scores: list[float] = []
    mae_scores: list[float] = []
    rmse_scores: list[float] = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        try:
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_val)
            r2_scores.append(r2_score(y_val, y_pred))
            mae_scores.append(mean_absolute_error(y_val, y_pred))
            rmse_scores.append(float(np.sqrt(mean_squared_error(y_val, y_pred))))
        except Exception:  # noqa: BLE001
            logger.exception("Fold %d failed", fold)
            continue

    if not r2_scores:
        return {}

    return {
        "cv_r2_mean": round(float(np.mean(r2_scores)), 4),
        "cv_r2_std": round(float(np.std(r2_scores)), 4),
        "cv_mae_mean": round(float(np.mean(mae_scores)), 2),
        "cv_mae_std": round(float(np.std(mae_scores)), 2),
        "cv_rmse_mean": round(float(np.mean(rmse_scores)), 2),
        "cv_rmse_std": round(float(np.std(rmse_scores)), 2),
        "n_folds": len(r2_scores),
    }


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute standard regression metrics for a single train/test split.

    Args:
        y_true: Ground truth target values.
        y_pred: Model predictions.

    Returns:
        Dict with R², MAE, RMSE, and MAPE.
    """
    if len(y_true) == 0:
        return {}

    mape_denom = np.where(np.abs(y_true) > 1e-6, y_true, 1.0)
    mape = float(np.mean(np.abs((y_true - y_pred) / mape_denom)) * 100)

    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mape_pct": round(mape, 2),
    }
