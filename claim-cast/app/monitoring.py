"""Drift detection and prediction logging using KS-test."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from scipy.stats import ks_2samp
from sqlalchemy.orm import Session

from app.database import ClaimPrediction, DriftLog

logger = logging.getLogger(__name__)


def log_prediction(
    db: Session,
    claim_id: str,
    severity_score: float,
    severity_label: str,
    triage_priority: int,
    model_version: str = "1.0.0",
) -> ClaimPrediction:
    """Persist a claim prediction result to the database.

    Args:
        db: SQLAlchemy database session.
        claim_id: Unique identifier for the claim.
        severity_score: Model confidence score for the predicted class.
        severity_label: Human-readable severity label (low/medium/high/critical).
        triage_priority: Integer triage priority (1=highest, 4=lowest).
        model_version: Version string of the model used for inference.

    Returns:
        Persisted ClaimPrediction ORM instance.
    """
    record = ClaimPrediction(
        claim_id=claim_id,
        severity_score=severity_score,
        severity_label=severity_label,
        triage_priority=triage_priority,
        model_version=model_version,
        created_at=datetime.now(UTC),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    logger.info("logged_prediction claim_id=%s severity=%s", claim_id, severity_label)
    return record


def compute_drift(reference: list[float], current: list[float]) -> dict[str, Any]:
    """Compute KS-test drift between a reference and current score distribution.

    Args:
        reference: Baseline severity score samples.
        current: Recent severity score samples to compare against baseline.

    Returns:
        Dict with ks_statistic, p_value, drift_detected flag, and optional error key.
    """
    if len(reference) < 10 or len(current) < 10:
        return {
            "ks_statistic": None,
            "p_value": None,
            "drift_detected": False,
            "error": "insufficient_samples",
        }
    stat, p = ks_2samp(reference, current)
    drift_detected = p < 0.05
    logger.info("drift_check ks=%.4f p=%.4f drift=%s", stat, p, drift_detected)
    return {
        "ks_statistic": round(float(stat), 4),
        "p_value": round(float(p), 4),
        "drift_detected": bool(drift_detected),
    }


def log_drift(
    db: Session,
    feature_name: str,
    ks_statistic: float,
    p_value: float,
    drift_detected: bool,
    sample_size: int,
) -> DriftLog:
    """Persist a drift detection result to the database.

    Args:
        db: SQLAlchemy database session.
        feature_name: Name of the feature checked for drift.
        ks_statistic: KS test statistic value.
        p_value: KS test p-value.
        drift_detected: True if drift was detected (p < 0.05).
        sample_size: Number of current samples used in the test.

    Returns:
        Persisted DriftLog ORM instance.
    """
    record = DriftLog(
        feature_name=feature_name,
        ks_statistic=ks_statistic,
        p_value=p_value,
        drift_detected=int(drift_detected),
        sample_size=sample_size,
        created_at=datetime.now(UTC),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_recent_scores(db: Session, limit: int = 200) -> list[float]:
    """Retrieve the most recent severity scores from prediction logs.

    Args:
        db: SQLAlchemy database session.
        limit: Maximum number of scores to return. Default 200.

    Returns:
        List of severity score floats ordered newest-first.
    """
    rows = (
        db.query(ClaimPrediction.severity_score)
        .order_by(ClaimPrediction.id.desc())
        .limit(limit)
        .all()
    )
    return [r[0] for r in rows]


def drift_summary(db: Session) -> dict:
    """Return a summary of recent drift detection results.

    Args:
        db: SQLAlchemy database session.

    Returns:
        Dict with total checks, alerts, and latest p-value.
    """
    total = db.query(DriftLog).count()
    alerts = db.query(DriftLog).filter(DriftLog.drift_detected == 1).count()
    latest = db.query(DriftLog).order_by(DriftLog.id.desc()).first()
    return {
        "total_checks": total,
        "total_alerts": alerts,
        "latest_p_value": latest.p_value if latest else None,
        "latest_drift_detected": bool(latest.drift_detected) if latest else None,
    }
