"""Extended tests for app/schemas.py."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas import (
    AnomalyRequest,
    AnomalyResponse,
    EnergyReadingIn,
    PredictResponse,
)


def _base_reading():
    return {
        "building_id": "bld-001",
        "timestamp": datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc),
        "hour": 12,
        "day_of_week": 0,
        "month": 1,
        "temperature_c": 20.0,
        "humidity_pct": 50.0,
        "occupancy": 100,
        "hvac_state": 1,
        "consumption_kwh": 5.0,
    }


def test_energy_reading_in_valid():
    r = EnergyReadingIn(**_base_reading())
    assert r.building_id == "bld-001"
    assert r.hour == 12


def test_energy_reading_in_bad_building_id():
    data = _base_reading()
    data["building_id"] = "bad id!"
    with pytest.raises(ValidationError):
        EnergyReadingIn(**data)


def test_energy_reading_in_hour_out_of_range():
    data = _base_reading()
    data["hour"] = 25
    with pytest.raises(ValidationError):
        EnergyReadingIn(**data)


def test_energy_reading_in_temperature_out_of_range():
    data = _base_reading()
    data["temperature_c"] = 100.0
    with pytest.raises(ValidationError):
        EnergyReadingIn(**data)


def test_predict_response_fields():
    pr = PredictResponse(
        building_id="b1",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        predicted_kwh=3.5,
        model_version="1.0",
        latency_ms=12.5,
    )
    assert pr.predicted_kwh == pytest.approx(3.5)
    assert pr.model_version == "1.0"


def test_anomaly_request_defaults():
    ar = AnomalyRequest(
        building_id="b2",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        consumption_kwh=10.0,
        hour=8,
        day_of_week=1,
        month=3,
    )
    assert ar.temperature_c == pytest.approx(20.0)
    assert ar.occupancy == 0


def test_anomaly_response_is_anomaly_field():
    resp = AnomalyResponse(
        building_id="b3",
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        consumption_kwh=100.0,
        anomaly_score=0.95,
        is_anomaly=True,
        severity="high",
        latency_ms=5.0,
    )
    assert resp.is_anomaly is True
    assert resp.severity == "high"
