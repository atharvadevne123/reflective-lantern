"""Extended tests for metrics helpers."""

from __future__ import annotations

import pytest

from app.metrics import (
    PredictionMetrics,
    format_metrics_prometheus,
    metrics_to_dict,
    prediction_metrics_empty,
)


def _make_metrics(**kwargs) -> PredictionMetrics:
    defaults = dict(
        total_predictions=100,
        viral_count=30,
        viral_rate=0.3,
        avg_confidence=0.75,
        avg_latency_ms=12.5,
        model_version="1.0.0",
        drifted_features=[],
    )
    defaults.update(kwargs)
    return PredictionMetrics(**defaults)


def test_prediction_metrics_empty_zero_values() -> None:
    m = prediction_metrics_empty()
    assert m.total_predictions == 0
    assert m.viral_rate == 0.0
    assert m.drifted_features == []


def test_prediction_metrics_empty_custom_version() -> None:
    m = prediction_metrics_empty("2.3.1")
    assert m.model_version == "2.3.1"


def test_to_dict_has_expected_keys() -> None:
    m = _make_metrics()
    d = m.to_dict()
    assert "total_predictions" in d
    assert "viral_rate" in d
    assert "avg_confidence" in d
    assert "drifted_features" in d


def test_metrics_to_dict_matches_to_dict() -> None:
    m = _make_metrics()
    assert metrics_to_dict(m) == m.to_dict()


def test_format_prometheus_contains_metric_names() -> None:
    m = _make_metrics()
    prom = format_metrics_prometheus(m)
    assert "social_pulse_total_predictions" in prom
    assert "social_pulse_viral_rate" in prom
    assert "social_pulse_avg_confidence" in prom
    assert "social_pulse_avg_latency_ms" in prom


def test_format_prometheus_ends_with_newline() -> None:
    m = _make_metrics()
    assert format_metrics_prometheus(m).endswith("\n")


def test_format_prometheus_includes_total_count() -> None:
    m = _make_metrics(total_predictions=42)
    assert "42" in format_metrics_prometheus(m)


def test_viral_rate_in_to_dict() -> None:
    m = _make_metrics(viral_count=50, total_predictions=100, viral_rate=0.5)
    d = m.to_dict()
    assert d["viral_rate"] == pytest.approx(0.5)


def test_drifted_features_list_preserved() -> None:
    m = _make_metrics(drifted_features=["feat_a", "feat_b"])
    d = m.to_dict()
    assert d["drifted_features"] == ["feat_a", "feat_b"]
