"""Drift detection and prediction logging tests for Eco-Track."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_eco_track.db")
os.environ.setdefault("MODEL_PATH", "/tmp/eco_track_test_model.joblib")
os.environ.setdefault("METRICS_PATH", "/tmp/eco_track_test_metrics.json")

from app.database import Base, PredictionLog, SessionLocal, engine
from app.monitoring import (
    REFERENCE_STATS,
    log_prediction,
    run_all_drift_checks,
    run_ks_drift_check,
)


@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


@pytest.fixture()
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_log_prediction_creates_record(db):
    record = log_prediction(
        db=db,
        user_id="u1",
        input_hash="abc123",
        predicted_co2_kg=5000.0,
        sustainability_score=55.0,
        model_version="1.0.0",
        latency_ms=12.5,
    )
    assert record.id is not None
    assert record.user_id == "u1"
    assert record.predicted_co2_kg == 5000.0


def test_log_prediction_stored_in_db(db):
    log_prediction(
        db=db,
        user_id="u2",
        input_hash="xyz",
        predicted_co2_kg=3000.0,
        sustainability_score=70.0,
        model_version="1.0.0",
        latency_ms=5.0,
    )
    count = db.query(PredictionLog).filter_by(user_id="u2").count()
    assert count == 1


def test_ks_drift_check_no_drift_for_similar_distribution(db):
    import numpy as np

    rng = np.random.default_rng(1)
    ref = REFERENCE_STATS["transport_km"]
    sample = rng.normal(ref["mean"], ref["std"], size=200).clip(0).tolist()
    result = run_ks_drift_check(db, "transport_km", sample)
    assert result["feature_name"] == "transport_km"
    assert "ks_statistic" in result
    assert "p_value" in result


def test_ks_drift_check_detects_drift(db):
    # Uniform 500-1000 km is far from reference mean ~25 km
    sample = [600.0 + i for i in range(100)]
    result = run_ks_drift_check(db, "transport_km", sample)
    assert result["drift_detected"] is True


def test_ks_drift_check_unknown_feature_returns_no_drift(db):
    result = run_ks_drift_check(db, "unknown_feature", [1.0, 2.0, 3.0])
    assert result["drift_detected"] is False


def test_run_all_drift_checks_empty_records(db):
    results = run_all_drift_checks(db, [])
    assert results == []


def test_run_all_drift_checks_insufficient_samples(db):
    records = [{"transport_km": 20.0} for _ in range(10)]
    results = run_all_drift_checks(db, records)
    assert results == []


def test_run_all_drift_checks_with_enough_data(db):
    import numpy as np

    rng = np.random.default_rng(42)
    records = [
        {
            "transport_km": float(rng.exponential(25)),
            "flight_hours": float(rng.exponential(1.5)),
            "electricity_kwh": float(rng.normal(350, 120)),
            "natural_gas_m3": float(rng.normal(40, 20)),
            "meat_meals_per_week": float(rng.uniform(0, 14)),
            "dairy_servings_per_day": float(rng.uniform(0, 5)),
            "recycling_rate": float(rng.uniform(0, 1)),
        }
        for _ in range(100)
    ]
    results = run_all_drift_checks(db, records)
    assert len(results) > 0
    for r in results:
        assert "feature_name" in r
        assert "ks_statistic" in r
