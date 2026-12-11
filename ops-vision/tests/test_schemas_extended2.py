"""Extended tests for ops-vision Pydantic schema validation."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.schemas import (
    BatchPredictRequest,
    MetricsPayload,
    MetricsResponse,
    RunbookSearchRequest,
    SeverityLevel,
)


VALID_METRICS = {
    "service_name": "auth-service",
    "cpu_usage_pct": 75.0,
    "memory_usage_pct": 60.0,
    "error_rate_per_min": 10.0,
    "latency_p99_ms": 200.0,
    "request_rate_per_sec": 50.0,
    "disk_io_util_pct": 40.0,
}


# ---------------------------------------------------------------------------
# MetricsPayload validation
# ---------------------------------------------------------------------------

def test_metrics_payload_valid():
    mp = MetricsPayload(**VALID_METRICS)
    assert mp.service_name == "auth-service"


def test_metrics_payload_strips_service_name():
    mp = MetricsPayload(**{**VALID_METRICS, "service_name": "  payments-api  "})
    assert mp.service_name == "payments-api"


def test_metrics_payload_cpu_out_of_range():
    with pytest.raises(ValidationError):
        MetricsPayload(**{**VALID_METRICS, "cpu_usage_pct": 110.0})


def test_metrics_payload_negative_cpu():
    with pytest.raises(ValidationError):
        MetricsPayload(**{**VALID_METRICS, "cpu_usage_pct": -1.0})


def test_metrics_payload_negative_error_rate():
    with pytest.raises(ValidationError):
        MetricsPayload(**{**VALID_METRICS, "error_rate_per_min": -5.0})


def test_metrics_payload_empty_service_name():
    with pytest.raises(ValidationError):
        MetricsPayload(**{**VALID_METRICS, "service_name": ""})


def test_metrics_payload_disk_io_over_100():
    with pytest.raises(ValidationError):
        MetricsPayload(**{**VALID_METRICS, "disk_io_util_pct": 101.0})


def test_metrics_payload_zero_values_valid():
    mp = MetricsPayload(**{**VALID_METRICS,
                           "cpu_usage_pct": 0.0,
                           "error_rate_per_min": 0.0,
                           "latency_p99_ms": 0.0})
    assert mp.cpu_usage_pct == 0.0


# ---------------------------------------------------------------------------
# SeverityLevel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["low", "medium", "high", "critical"])
def test_severity_level_values(level):
    sl = SeverityLevel(level)
    assert sl == level


def test_severity_level_invalid():
    with pytest.raises(ValueError):
        SeverityLevel("extreme")


# ---------------------------------------------------------------------------
# MetricsResponse
# ---------------------------------------------------------------------------

def test_metrics_response_valid():
    mr = MetricsResponse(
        total_predictions=100,
        incident_count=10,
        incident_rate=0.1,
        drift_alerts_24h=2,
        avg_confidence=0.85,
    )
    assert mr.incident_rate == 0.1


# ---------------------------------------------------------------------------
# RunbookSearchRequest
# ---------------------------------------------------------------------------

def test_runbook_search_request_valid():
    r = RunbookSearchRequest(query="database connection failure", top_k=5)
    assert r.top_k == 5


def test_runbook_search_request_too_short():
    with pytest.raises(ValidationError):
        RunbookSearchRequest(query="ab")


def test_runbook_search_request_top_k_zero():
    with pytest.raises(ValidationError):
        RunbookSearchRequest(query="valid query here", top_k=0)


def test_runbook_search_request_top_k_too_high():
    with pytest.raises(ValidationError):
        RunbookSearchRequest(query="valid query here", top_k=11)


# ---------------------------------------------------------------------------
# BatchPredictRequest
# ---------------------------------------------------------------------------

def test_batch_predict_request_valid():
    items = [MetricsPayload(**VALID_METRICS)] * 3
    req = BatchPredictRequest(items=items)
    assert req.total == 3 if hasattr(req, "total") else len(req.items) == 3


def test_batch_predict_request_empty_raises():
    with pytest.raises(ValidationError):
        BatchPredictRequest(items=[])
