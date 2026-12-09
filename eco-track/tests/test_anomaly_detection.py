"""Anomaly detection tests for Eco-Track."""

from __future__ import annotations

import numpy as np
import pytest

from app.anomaly_detection import (
    ANOMALY_FEATURES,
    batch_anomaly_scores,
    fit_anomaly_detector,
    score_anomaly,
)


@pytest.fixture(scope="module")
def fitted_detector():
    """Fit an IsolationForest on 50 synthetic records."""
    rng = np.random.default_rng(99)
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
        for _ in range(50)
    ]
    fit_anomaly_detector(records)
    return records


def test_fit_requires_minimum_records():
    with pytest.raises(ValueError):
        fit_anomaly_detector([{"transport_km": 1.0}] * 5)


def test_score_anomaly_returns_dict(fitted_detector):
    record = {
        "transport_km": 50.0,
        "flight_hours": 2.0,
        "electricity_kwh": 300.0,
        "natural_gas_m3": 35.0,
        "meat_meals_per_week": 5.0,
        "dairy_servings_per_day": 2.0,
        "recycling_rate": 0.6,
    }
    result = score_anomaly(record)
    assert "is_anomaly" in result
    assert "anomaly_score" in result
    assert isinstance(result["is_anomaly"], bool)


def test_score_anomaly_extreme_outlier_flagged(fitted_detector):
    # Extreme values far outside training distribution
    outlier = {
        "transport_km": 10000.0,
        "flight_hours": 1000.0,
        "electricity_kwh": 50000.0,
        "natural_gas_m3": 5000.0,
        "meat_meals_per_week": 500.0,
        "dairy_servings_per_day": 200.0,
        "recycling_rate": 0.0,
    }
    result = score_anomaly(outlier)
    assert result["is_anomaly"] is True


def test_batch_anomaly_scores_length(fitted_detector):
    records = fitted_detector[:5]
    results = batch_anomaly_scores(records)
    assert len(results) == 5


def test_batch_anomaly_scores_all_have_keys(fitted_detector):
    results = batch_anomaly_scores(fitted_detector[:3])
    for r in results:
        assert "is_anomaly" in r
        assert "anomaly_score" in r


def test_anomaly_features_count():
    assert len(ANOMALY_FEATURES) == 7
