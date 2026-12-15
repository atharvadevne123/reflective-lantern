"""Feature importance extraction and reporting for Eco-Track models."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def extract_feature_importances(
    model_bundle: dict[str, Any],
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Extract per-feature importances from the ensemble model bundle.

    Averages importances across XGBoost and RandomForest sub-estimators where available.

    Args:
        model_bundle: Dict with 'estimator' (VotingRegressor) and 'pipeline'.
        feature_names: Names corresponding to the pipeline output columns.

    Returns:
        List of dicts with 'feature', 'importance', and 'rank', sorted by importance.
    """
    estimator = model_bundle.get("estimator")
    if estimator is None:
        logger.warning("No estimator found in model bundle")
        return []

    importances_list: list[np.ndarray] = []

    for name, sub_est in getattr(estimator, "estimators_", []):
        try:
            if hasattr(sub_est, "feature_importances_"):
                importances_list.append(sub_est.feature_importances_)
        except Exception:  # noqa: BLE001
            logger.exception("Could not extract importances from %s", name)

    if not importances_list:
        logger.info("No feature importances available from ensemble sub-estimators")
        return []

    avg_importances = np.mean(importances_list, axis=0)
    total = avg_importances.sum()
    if total > 0:
        avg_importances = avg_importances / total

    ranked = sorted(
        zip(feature_names, avg_importances),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {
            "feature": feat,
            "importance": round(float(imp), 6),
            "rank": i + 1,
        }
        for i, (feat, imp) in enumerate(ranked)
    ]


def top_features(
    model_bundle: dict[str, Any],
    feature_names: list[str],
    n: int = 5,
) -> list[str]:
    """Return the names of the top *n* most important features.

    Args:
        model_bundle: Dict with 'estimator' key.
        feature_names: Names for each feature dimension.
        n: Number of top features to return.

    Returns:
        List of feature names sorted by importance descending.
    """
    importances = extract_feature_importances(model_bundle, feature_names)
    return [item["feature"] for item in importances[:n]]
