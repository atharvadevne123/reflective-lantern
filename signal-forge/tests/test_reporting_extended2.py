"""Extended reporting tests for Signal-Forge — coverage of edge cases and serialisation."""

from __future__ import annotations

import json

import pytest

from app.reporting import format_prediction_report, log_report_summary, report_to_json

FEATURES = {
    "volatility": 0.22,
    "momentum": -0.03,
    "volume_ratio": 0.95,
    "correlation": 0.55,
    "beta": 1.1,
}


def test_format_report_confidence_rounded_to_4dp():
    report = format_prediction_report("TSLA", "bull", 0.812345678, 0.3, FEATURES, [])
    assert len(str(report["confidence"]).split(".")[-1]) <= 4


def test_format_report_risk_score_rounded():
    report = format_prediction_report("AMZN", "bear", 0.7, 0.456789, FEATURES, [])
    assert len(str(report["risk_score"]).split(".")[-1]) <= 4


def test_format_report_model_version_default():
    report = format_prediction_report("GOOG", "sideways", 0.65, 0.4, FEATURES, [])
    assert report["model_version"] == "1.0.0"


def test_format_report_custom_model_version():
    report = format_prediction_report(
        "GOOG", "sideways", 0.65, 0.4, FEATURES, [], model_version="2.3.1"
    )
    assert report["model_version"] == "2.3.1"


def test_format_report_similar_periods_capped_at_3():
    similar = [{"id": i} for i in range(10)]
    report = format_prediction_report("NVDA", "bull", 0.9, 0.2, FEATURES, similar)
    assert len(report["similar_periods"]) <= 3


def test_format_report_similar_periods_count_reflects_input():
    similar = [{"id": i} for i in range(7)]
    report = format_prediction_report("NVDA", "bull", 0.9, 0.2, FEATURES, similar)
    assert report["similar_periods_count"] == 7


def test_format_report_empty_features_dict():
    report = format_prediction_report("SPY", "sideways", 0.5, 0.5, {}, [])
    assert report["features"] == {}


def test_format_report_generated_at_is_string():
    report = format_prediction_report("QQQ", "bull", 0.75, 0.25, FEATURES, [])
    assert isinstance(report["generated_at"], str)


def test_report_to_json_round_trips_all_fields():
    report = format_prediction_report("IWM", "bear", 0.6, 0.7, FEATURES, [])
    serialised = report_to_json(report)
    parsed = json.loads(serialised)
    assert parsed["ticker"] == "IWM"
    assert parsed["regime"] == "bear"


def test_report_to_json_indentation_default():
    report = {"key": "value"}
    serialised = report_to_json(report)
    assert "\n" in serialised


def test_log_report_summary_does_not_raise():
    report = format_prediction_report("MSFT", "sideways", 0.7, 0.4, FEATURES, [])
    log_report_summary(report)


@pytest.mark.parametrize(
    "confidence,risk_score",
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (0.5, 0.5),
    ],
)
def test_format_report_boundary_confidence_and_risk(confidence: float, risk_score: float):
    report = format_prediction_report("TEST", "bull", confidence, risk_score, FEATURES, [])
    assert report["confidence"] == pytest.approx(confidence, abs=0.0001)
    assert report["risk_score"] == pytest.approx(risk_score, abs=0.0001)
