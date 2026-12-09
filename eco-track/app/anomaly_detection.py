"""Anomaly detection module for Eco-Track using IsolationForest."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "transport_km",
    "flight_hours",
    "electricity_kwh",
    "natural_gas_m3",
    "meat_meals_per_week",
    "dairy_servings_per_day",
    "recycling_rate",
]

_iso_forest: IsolationForest | None = None


def _build_isolation_forest(contamination: float = 0.05) -> IsolationForest:
    """Create an IsolationForest with sensible defaults."""
    return IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )


def fit_anomaly_detector(records: list[dict[str, float]]) -> IsolationForest:
    """Train an IsolationForest on a list of activity records.

    Args:
        records: List of dicts with ANOMALY_FEATURES keys.

    Returns:
        A fitted IsolationForest instance.
    """
    global _iso_forest
    if len(records) < 10:
        raise ValueError(f"Need at least 10 records to fit anomaly detector, got {len(records)}")
    matrix = np.array(
        [[float(r.get(f, 0.0)) for f in ANOMALY_FEATURES] for r in records],
        dtype=np.float32,
    )
    _iso_forest = _build_isolation_forest()
    _iso_forest.fit(matrix)
    logger.info("IsolationForest fitted on %d records", len(records))
    return _iso_forest


def score_anomaly(record: dict[str, float]) -> dict[str, Any]:
    """Return anomaly score for a single activity record.

    Args:
        record: Activity dict with ANOMALY_FEATURES keys.

    Returns:
        Dict with 'is_anomaly' (bool) and 'anomaly_score' (float, negative = more anomalous).
    """
    if _iso_forest is None:
        return {"is_anomaly": False, "anomaly_score": 0.0, "reason": "detector_not_fitted"}

    vec = np.array(
        [[float(record.get(f, 0.0)) for f in ANOMALY_FEATURES]], dtype=np.float32
    )
    score = float(_iso_forest.score_samples(vec)[0])
    is_anomaly = _iso_forest.predict(vec)[0] == -1

    if is_anomaly:
        logger.warning("Anomaly detected: score=%.4f record=%s", score, record)

    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": round(score, 6),
    }


def batch_anomaly_scores(records: list[dict[str, float]]) -> list[dict[str, Any]]:
    """Score a batch of records for anomalies.

    Args:
        records: List of activity dicts.

    Returns:
        List of anomaly result dicts, one per record.
    """
    return [score_anomaly(r) for r in records]
