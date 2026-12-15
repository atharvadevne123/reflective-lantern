"""Extended tests for /api/v1 endpoints: version, drift, batch predict."""

from __future__ import annotations

import pytest


def test_version_endpoint_returns_200(client) -> None:
    resp = client.get("/api/v1/version")
    assert resp.status_code == 200


def test_version_contains_version_field(client) -> None:
    data = client.get("/api/v1/version").json()
    assert "version" in data
    assert data["version"]


def test_version_contains_api_version(client) -> None:
    data = client.get("/api/v1/version").json()
    assert "api_version" in data
    assert data["api_version"] == "v1"


def test_version_contains_python_version(client) -> None:
    data = client.get("/api/v1/version").json()
    assert "python_version" in data
    assert data["python_version"].startswith("3.")


def test_drift_endpoint_returns_200(client) -> None:
    resp = client.get("/api/v1/drift")
    assert resp.status_code == 200


def test_drift_response_has_expected_keys(client) -> None:
    data = client.get("/api/v1/drift").json()
    assert isinstance(data, dict)


def test_batch_predict_empty_list_rejected(client) -> None:
    resp = client.post("/api/v1/predict/batch", json={"items": []})
    assert resp.status_code == 422


def test_batch_predict_single_item(client, predict_payload) -> None:
    resp = client.post("/api/v1/predict/batch", json={"items": [predict_payload]})
    assert resp.status_code == 200
    data = resp.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1


def test_batch_predict_multiple_items(client, predict_payload) -> None:
    resp = client.post(
        "/api/v1/predict/batch", json={"items": [predict_payload, predict_payload]}
    )
    assert resp.status_code == 200
    assert len(resp.json()["predictions"]) == 2


def test_batch_predict_response_has_count(client, predict_payload) -> None:
    resp = client.post("/api/v1/predict/batch", json={"items": [predict_payload]})
    data = resp.json()
    assert "count" in data
    assert data["count"] == 1


@pytest.mark.parametrize(
    "n_items",
    [1, 5, 10],
)
def test_batch_predict_returns_correct_count(
    client, predict_payload, n_items: int
) -> None:
    resp = client.post(
        "/api/v1/predict/batch", json={"items": [predict_payload] * n_items}
    )
    assert resp.status_code == 200
    assert resp.json()["count"] == n_items


def test_health_contains_uptime(client) -> None:
    data = client.get("/api/v1/health").json()
    assert "uptime_seconds" in data


def test_metrics_model_version_not_none(client) -> None:
    data = client.get("/api/v1/metrics").json()
    assert data.get("model_version") is not None


def test_predict_request_id_in_response(client, predict_payload) -> None:
    resp = client.post("/api/v1/predict", json=predict_payload)
    data = resp.json()
    assert "request_id" in data
    assert data["request_id"]


def test_predict_carrier_in_response(client, predict_payload) -> None:
    resp = client.post("/api/v1/predict", json=predict_payload)
    assert resp.json().get("carrier") == predict_payload["carrier"]


def test_predict_large_distance(client, predict_payload) -> None:
    payload = {**predict_payload, "distance_km": 9999.0}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_minutes"] > 0


def test_predict_minimum_valid_weight(client, predict_payload) -> None:
    payload = {**predict_payload, "weight_kg": 0.01}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_weekend_flag(client, predict_payload) -> None:
    payload = {**predict_payload, "day_of_week": 6}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


@pytest.mark.parametrize(
    "hour",
    [0, 6, 9, 12, 17, 23],
)
def test_predict_all_hours_of_day(client, predict_payload, hour: int) -> None:
    payload = {**predict_payload, "hour_of_day": hour}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200, f"Hour {hour} returned {resp.status_code}"
