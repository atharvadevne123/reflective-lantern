"""Extended tests for signal-forge app/reporting.py."""

from __future__ import annotations

import json

import pytest

from app.reporting import format_prediction_report, log_report_summary, report_to_json


def _report(**overrides) -> dict:
    result = format_prediction_report(
        ticker="AAPL",
        regime="bullish",
        confidence=0.85,
        risk_score=0.3,
        features={"momentum": 0.7, "volatility": 0.2},
        similar_periods=[{"period": "2020-Q1", "distance": 0.1}],
        model_version="1.0.0",
    )
    result.update(overrides)
    return result


class TestFormatPredictionReportExtended:
    def test_has_ticker(self) -> None:
        result = format_prediction_report(
            ticker="TSLA",
            regime="bearish",
            confidence=0.6,
            risk_score=0.7,
            features={},
            similar_periods=[],
        )
        assert result["ticker"] == "TSLA"

    def test_has_regime(self) -> None:
        result = format_prediction_report(
            ticker="X",
            regime="neutral",
            confidence=0.5,
            risk_score=0.5,
            features={},
            similar_periods=[],
        )
        assert result["regime"] == "neutral"

    def test_confidence_rounded(self) -> None:
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.123456,
            risk_score=0.5,
            features={},
            similar_periods=[],
        )
        assert result["confidence"] == pytest.approx(0.1235, abs=0.0001)

    def test_risk_score_rounded(self) -> None:
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.5,
            risk_score=0.123456,
            features={},
            similar_periods=[],
        )
        assert result["risk_score"] == pytest.approx(0.1235, abs=0.0001)

    def test_has_risk_tier(self) -> None:
        result = format_prediction_report(
            ticker="X", regime="X", confidence=0.5, risk_score=0.5, features={}, similar_periods=[]
        )
        assert "risk_tier" in result

    def test_similar_periods_count(self) -> None:
        periods = [{"p": i} for i in range(5)]
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.5,
            risk_score=0.5,
            features={},
            similar_periods=periods,
        )
        assert result["similar_periods_count"] == 5

    def test_similar_periods_capped_at_three(self) -> None:
        periods = [{"p": i} for i in range(5)]
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.5,
            risk_score=0.5,
            features={},
            similar_periods=periods,
        )
        assert len(result["similar_periods"]) <= 3

    def test_model_version_stored(self) -> None:
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.5,
            risk_score=0.5,
            features={},
            similar_periods=[],
            model_version="2.0.0",
        )
        assert result["model_version"] == "2.0.0"

    def test_has_generated_at(self) -> None:
        result = format_prediction_report(
            ticker="X", regime="X", confidence=0.5, risk_score=0.5, features={}, similar_periods=[]
        )
        assert "generated_at" in result

    def test_features_rounded(self) -> None:
        result = format_prediction_report(
            ticker="X",
            regime="X",
            confidence=0.5,
            risk_score=0.5,
            features={"v": 0.123456},
            similar_periods=[],
        )
        assert result["features"]["v"] == pytest.approx(0.1235, abs=0.0001)


class TestReportToJsonExtended:
    def test_returns_string(self) -> None:
        assert isinstance(report_to_json(_report()), str)

    def test_valid_json(self) -> None:
        s = report_to_json(_report())
        parsed = json.loads(s)
        assert isinstance(parsed, dict)

    def test_contains_ticker(self) -> None:
        s = report_to_json(_report())
        assert "AAPL" in s

    def test_empty_report_still_valid_json(self) -> None:
        s = report_to_json({})
        assert s.strip() == "{}"

    def test_indentation_applied(self) -> None:
        s = report_to_json(_report(), indent=2)
        assert "\n" in s


class TestLogReportSummaryExtended:
    def test_no_exception_on_valid_report(self) -> None:
        log_report_summary(_report())

    def test_no_exception_on_empty_report(self) -> None:
        log_report_summary({})

    def test_no_exception_with_missing_keys(self) -> None:
        log_report_summary({"ticker": "X"})
