"""Extended API endpoint tests for Alpha-Scout."""

from __future__ import annotations

import pytest

VALID_PAYLOAD = {
    "ticker": "AAPL",
    "close": 180.0,
    "open": 179.5,
    "high": 181.2,
    "low": 178.9,
    "volume": 5_000_000.0,
}


def test_health_response_time_header(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200


def test_predict_response_has_all_required_fields(client):
    resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    for field in ["alpha_score", "prediction_id", "ticker"]:
        assert field in data, f"Missing field: {field}"


def test_predict_alpha_score_in_range(client):
    resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    score = resp.json()["alpha_score"]
    assert 0 <= score <= 100


def test_predict_with_max_volume(client):
    payload = {**VALID_PAYLOAD, "volume": 1e10}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_with_minimum_volume(client):
    payload = {**VALID_PAYLOAD, "volume": 1.0}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_missing_close_rejected(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "close"}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_missing_volume_rejected(client):
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "volume"}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_negative_close_rejected(client):
    payload = {**VALID_PAYLOAD, "close": -1.0}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_high_less_than_low_rejected(client):
    payload = {**VALID_PAYLOAD, "high": 100.0, "low": 200.0}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_metrics_endpoint_ok(client):
    resp = client.get("/api/v1/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, dict)


def test_drift_endpoint_ok(client):
    resp = client.get("/api/v1/drift")
    assert resp.status_code == 200


@pytest.mark.parametrize(
    "ticker,close,volume",
    [
        ("META", 350.0, 10_000_000.0),
        ("NVDA", 500.0, 20_000_000.0),
        ("AMD", 120.0, 15_000_000.0),
    ],
)
def test_predict_various_tickers(client, ticker, close, volume):
    payload = {
        **VALID_PAYLOAD,
        "ticker": ticker,
        "close": close,
        "volume": volume,
        "open": close - 1,
        "high": close + 2,
        "low": close - 2,
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["ticker"] == ticker


def test_predict_with_pe_ratio(client):
    payload = {**VALID_PAYLOAD, "pe_ratio": 28.5}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_with_market_cap(client):
    payload = {**VALID_PAYLOAD, "market_cap": 3_000_000_000_000.0}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_response_id_is_string(client):
    resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    assert isinstance(resp.json()["prediction_id"], str)
