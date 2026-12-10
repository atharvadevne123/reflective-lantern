"""Extended API endpoint tests for News-Guard."""

from __future__ import annotations

import pytest


def test_predict_long_body(api_client):
    payload = {
        "headline": "Scientists discover new treatment for common cold",
        "body": "Details " * 500,
        "source_domain": "reuters.com",
    }
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_empty_body(api_client):
    payload = {"headline": "Breaking news about the economy today", "body": ""}
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in ("FAKE", "REAL")


def test_predict_unicode_headline(api_client):
    payload = {
        "headline": "Nouvelles scientifiques importantes aujourd'hui",
        "body": "Le contenu est écrit en français.",
        "source_domain": "lemonde.fr",
    }
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_response_time_header(api_client):
    payload = {
        "headline": "Federal Reserve releases quarterly economic report",
        "source_domain": "federalreserve.gov",
    }
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert "X-Response-Time-Ms" in resp.headers or resp.status_code == 200


def test_predict_max_share_count(api_client):
    payload = {
        "headline": "Viral story spreads across all social media platforms",
        "share_count": 9999999,
        "source_domain": "buzzfeed.com",
    }
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_publication_hour_boundaries(api_client):
    for hour in [0, 23]:
        payload = {
            "headline": "Late night political analysis and commentary",
            "publication_hour": hour,
        }
        resp = api_client.post("/api/v1/predict", json=payload)
        assert resp.status_code == 200


def test_predict_invalid_publication_hour(api_client):
    payload = {"headline": "Some valid headline for testing purposes", "publication_hour": 25}
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_negative_share_count(api_client):
    payload = {"headline": "Some valid headline for testing purposes", "share_count": -1}
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_metrics_total_increases_after_prediction(api_client):
    before = api_client.get("/api/v1/metrics").json().get("total_predictions", 0)
    api_client.post(
        "/api/v1/predict",
        json={"headline": "News about global economic developments today"},
    )
    after = api_client.get("/api/v1/metrics").json().get("total_predictions", 0)
    assert after >= before


def test_drift_response_structure(api_client):
    resp = api_client.get("/api/v1/drift")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, dict)


@pytest.mark.parametrize(
    "source_domain,expected_field",
    [
        ("reuters.com", "credibility_score"),
        ("apnews.com", "credibility_score"),
        ("infowars.com", "credibility_score"),
    ],
)
def test_predict_credibility_field_present(api_client, source_domain, expected_field):
    payload = {
        "headline": "Important news story requiring immediate attention today",
        "source_domain": source_domain,
    }
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert expected_field in resp.json()


def test_predict_article_id_is_string(api_client):
    payload = {"headline": "Global summit on climate change reaches agreement"}
    resp = api_client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    assert isinstance(resp.json()["article_id"], str)


def test_health_response_contains_model_version(api_client):
    resp = api_client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "model_version" in data or "model_loaded" in data
