"""Model training and prediction tests for Eco-Track."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_eco_track.db")
os.environ.setdefault("MODEL_PATH", "/tmp/eco_track_test_model.joblib")
os.environ.setdefault("METRICS_PATH", "/tmp/eco_track_test_metrics.json")

from app.features import compute_sustainability_score
from app.model import (
    _generate_training_data,
    get_metrics,
    predict,
    train_model,
)


@pytest.fixture(scope="module", autouse=True)
def trained_model():
    train_model()


def test_training_produces_metrics():
    metrics = get_metrics()
    assert "r2" in metrics
    assert metrics["r2"] > 0.5


def test_training_produces_valid_mae():
    metrics = get_metrics()
    assert "mae" in metrics
    assert metrics["mae"] > 0


def test_training_records_sample_count():
    metrics = get_metrics()
    assert metrics.get("train_samples", 0) >= 1000


def test_predict_returns_dict():
    result = predict({"transport_km": 30.0, "electricity_kwh": 300.0})
    assert isinstance(result, dict)
    assert "predicted_co2_kg" in result
    assert "sustainability_score" in result


def test_predict_co2_is_positive():
    result = predict({"transport_km": 10.0})
    assert result["predicted_co2_kg"] > 0


def test_predict_score_in_range():
    result = predict({"transport_km": 10.0})
    assert 0 <= result["sustainability_score"] <= 100


def test_predict_deterministic():
    input_data = {"transport_km": 50.0, "electricity_kwh": 400.0}
    r1 = predict(input_data)
    r2 = predict(input_data)
    assert r1["predicted_co2_kg"] == r2["predicted_co2_kg"]


def test_predict_returns_model_version():
    result = predict({})
    assert result.get("model_version") is not None


def test_generate_training_data_shape():
    df, y = _generate_training_data(n=100)
    assert len(df) == 100
    assert len(y) == 100


def test_generate_training_data_positive_targets():
    _, y = _generate_training_data(n=200)
    assert (y > 0).all()


@pytest.mark.parametrize(
    "co2_kg,expected_range",
    [
        (1000, (90, 100)),
        (3000, (70, 89)),
        (5000, (50, 69)),
        (7500, (30, 49)),
        (10000, (0, 29)),
    ],
)
def test_sustainability_score_bands(co2_kg, expected_range):
    score = compute_sustainability_score(co2_kg)
    low, high = expected_range
    assert low <= score <= high, f"co2={co2_kg}: score={score} not in [{low},{high}]"


def test_high_carbon_vs_low_carbon_scores():
    low = predict(
        {
            "transport_km": 5.0,
            "flight_hours": 0.0,
            "electricity_kwh": 80.0,
            "recycling_rate": 0.9,
        }
    )
    high = predict(
        {
            "transport_km": 400.0,
            "flight_hours": 8.0,
            "electricity_kwh": 1000.0,
            "recycling_rate": 0.0,
        }
    )
    assert low["sustainability_score"] > high["sustainability_score"]
    assert low["predicted_co2_kg"] < high["predicted_co2_kg"]
