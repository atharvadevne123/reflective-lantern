"""API endpoint tests for Eco-Track."""

from __future__ import annotations

import pytest


def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_version_endpoint(client):
    resp = client.get("/version")
    assert resp.status_code == 200
    assert "version" in resp.json()


def test_predict_happy_path(client, sample_activity):
    resp = client.post("/api/v1/predict", json=sample_activity)
    assert resp.status_code == 200
    data = resp.json()
    assert "predicted_co2_kg" in data
    assert "sustainability_score" in data
    assert data["predicted_co2_kg"] > 0
    assert 0 <= data["sustainability_score"] <= 100


def test_predict_low_carbon_has_high_score(client, low_carbon_activity):
    resp = client.post("/api/v1/predict", json=low_carbon_activity)
    assert resp.status_code == 200
    data = resp.json()
    assert data["sustainability_score"] > 50


def test_predict_high_carbon_has_low_score(client, high_carbon_activity):
    resp = client.post("/api/v1/predict", json=high_carbon_activity)
    assert resp.status_code == 200
    data = resp.json()
    assert data["sustainability_score"] < 60


def test_predict_default_values(client):
    resp = client.post("/api/v1/predict", json={})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_co2_kg"] >= 0


def test_predict_zero_emissions(client):
    payload = {
        "transport_km": 0.0,
        "flight_hours": 0.0,
        "electricity_kwh": 0.0,
        "natural_gas_m3": 0.0,
        "meat_meals_per_week": 0.0,
        "dairy_servings_per_day": 0.0,
        "recycling_rate": 1.0,
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_returns_model_version(client, sample_activity):
    resp = client.post("/api/v1/predict", json=sample_activity)
    assert resp.status_code == 200
    assert "model_version" in resp.json()


@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("transport_km", -10),
        ("recycling_rate", 2.0),
        ("flight_hours", -1),
        ("meat_meals_per_week", 100),
    ],
)
def test_predict_rejects_invalid_input(client, sample_activity, bad_field, bad_value):
    payload = {**sample_activity, bad_field: bad_value}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_user_id_too_long(client, sample_activity):
    payload = {**sample_activity, "user_id": "x" * 65}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_metrics_endpoint(client):
    resp = client.get("/api/v1/metrics")
    assert resp.status_code == 200
    assert "metrics" in resp.json()


def test_correlation_id_propagated(client, sample_activity):
    resp = client.post(
        "/api/v1/predict",
        json=sample_activity,
        headers={"X-Correlation-ID": "test-cid-123"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("X-Correlation-ID") == "test-cid-123"


def test_response_time_header_present(client, sample_activity):
    resp = client.post("/api/v1/predict", json=sample_activity)
    assert "X-Response-Time-Ms" in resp.headers


@pytest.mark.parametrize("transport_km", [0, 10, 50, 100, 300])
def test_predict_various_transport(client, transport_km):
    payload = {
        "transport_km": transport_km,
        "recycling_rate": 0.5,
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_co2_kg"] >= 0
