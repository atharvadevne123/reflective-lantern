"""Drift detection and prediction logging for Eco-Track."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
from scipy import stats
from sqlalchemy.orm import Session

from app.database import DriftReport, PredictionLog

logger = logging.getLogger(__name__)

# Reference distribution statistics for key features (from training data)
REFERENCE_STATS: dict[str, dict[str, float]] = {
    "transport_km": {"mean": 25.0, "std": 25.0},
    "flight_hours": {"mean": 1.5, "std": 1.5},
    "electricity_kwh": {"mean": 350.0, "std": 120.0},
    "natural_gas_m3": {"mean": 40.0, "std": 20.0},
    "meat_meals_per_week": {"mean": 7.0, "std": 4.0},
    "dairy_servings_per_day": {"mean": 2.5, "std": 1.4},
    "recycling_rate": {"mean": 0.5, "std": 0.29},
}

P_VALUE_THRESHOLD = 0.05


def log_prediction(
    db: Session,
    user_id: str,
    input_hash: str,
    predicted_co2_kg: float,
    sustainability_score: float,
    model_version: str,
    latency_ms: float,
    extra: dict[str, Any] | None = None,
) -> PredictionLog:
    """Persist a prediction audit record."""
    record = PredictionLog(
        user_id=user_id,
        input_hash=input_hash,
        predicted_co2_kg=predicted_co2_kg,
        sustainability_score=sustainability_score,
        model_version=model_version,
        latency_ms=latency_ms,
        extra=json.dumps(extra or {}),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    logger.debug("Prediction logged: user=%s co2=%.2f", user_id, predicted_co2_kg)
    return record


def run_ks_drift_check(
    db: Session,
    feature_name: str,
    sample_values: list[float],
) -> dict[str, Any]:
    """Run a KS test comparing live samples against the reference distribution.

    Returns a dict with ks_statistic, p_value, and drift_detected flag.
    """
    if feature_name not in REFERENCE_STATS:
        logger.warning("No reference stats for feature %s", feature_name)
        return {"drift_detected": False, "reason": "unknown_feature"}

    ref = REFERENCE_STATS[feature_name]
    reference_sample = np.random.default_rng(0).normal(
        loc=ref["mean"], scale=ref["std"], size=max(len(sample_values), 200)
    )
    ks_stat, p_val = stats.ks_2samp(reference_sample, sample_values)
    drift = bool(p_val < P_VALUE_THRESHOLD)

    report = DriftReport(
        feature_name=feature_name,
        ks_statistic=float(ks_stat),
        p_value=float(p_val),
        drift_detected=int(drift),
        sample_size=len(sample_values),
        created_at=datetime.now(UTC),
    )
    db.add(report)
    db.commit()

    if drift:
        logger.warning(
            "Drift detected for %s: KS=%.4f p=%.6f", feature_name, ks_stat, p_val
        )

    return {
        "feature_name": feature_name,
        "ks_statistic": round(float(ks_stat), 6),
        "p_value": round(float(p_val), 6),
        "drift_detected": drift,
        "sample_size": len(sample_values),
    }


def run_all_drift_checks(
    db: Session, recent_records: list[dict[str, float]]
) -> list[dict[str, Any]]:
    """Run KS drift checks for all monitored features."""
    if not recent_records:
        logger.info("No recent records for drift check")
        return []

    results = []
    for feature in REFERENCE_STATS:
        values = [r[feature] for r in recent_records if feature in r]
        if len(values) < 30:
            logger.debug("Not enough samples for %s drift check (%d)", feature, len(values))
            continue
        result = run_ks_drift_check(db, feature, values)
        results.append(result)
    return results
