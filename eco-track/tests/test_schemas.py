"""Pydantic schema validation tests for Eco-Track."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import ActivityInput, PredictionResponse


def test_activity_input_defaults():
    obj = ActivityInput()
    assert obj.user_id == "anonymous"
    assert obj.transport_km == 0.0
    assert obj.recycling_rate == 0.5


def test_activity_input_valid():
    obj = ActivityInput(
        user_id="alice",
        transport_km=50.0,
        flight_hours=2.0,
        recycling_rate=0.7,
    )
    assert obj.user_id == "alice"
    assert obj.transport_km == 50.0


def test_activity_input_strips_whitespace():
    obj = ActivityInput(user_id="  bob  ")
    assert obj.user_id == "bob"


@pytest.mark.parametrize(
    "field,value",
    [
        ("transport_km", -1),
        ("transport_km", 6000),
        ("recycling_rate", -0.1),
        ("recycling_rate", 1.1),
        ("flight_hours", -5),
        ("flight_hours", 200),
        ("meat_meals_per_week", 50),
    ],
)
def test_activity_input_rejects_out_of_range(field, value):
    with pytest.raises(ValidationError):
        ActivityInput(**{field: value})


def test_activity_input_user_id_max_length():
    with pytest.raises(ValidationError):
        ActivityInput(user_id="x" * 65)


def test_prediction_response_construction():
    resp = PredictionResponse(
        predicted_co2_kg=5000.0,
        sustainability_score=55.0,
        model_version="1.0.0",
        input_hash="abc123",
    )
    assert resp.predicted_co2_kg == 5000.0
    assert resp.correlation_id is None


def test_prediction_response_with_correlation_id():
    resp = PredictionResponse(
        predicted_co2_kg=3000.0,
        sustainability_score=70.0,
        model_version="1.0.0",
        input_hash="def456",
        correlation_id="cid-99",
    )
    assert resp.correlation_id == "cid-99"
