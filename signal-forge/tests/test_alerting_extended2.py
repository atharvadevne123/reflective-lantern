"""Extended tests for signal-forge alerting module."""

from __future__ import annotations

import pytest

from app.alerting import (
    CRITICAL_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    Alert,
    check_drift_alert,
    check_risk_alert,
)


class TestAlertDataclass:
    def test_alert_has_expected_fields(self):
        a = Alert(level="WARNING", message="msg", context={}, triggered_at="2024-01-01T00:00:00")
        assert a.level == "WARNING"
        assert a.message == "msg"
        assert isinstance(a.context, dict)
        assert isinstance(a.triggered_at, str)


class TestThresholds:
    def test_critical_above_high(self):
        assert CRITICAL_RISK_THRESHOLD > HIGH_RISK_THRESHOLD

    def test_high_threshold_in_range(self):
        assert 0.0 < HIGH_RISK_THRESHOLD < 1.0

    def test_critical_threshold_in_range(self):
        assert 0.0 < CRITICAL_RISK_THRESHOLD <= 1.0


class TestCheckRiskAlert:
    def test_below_threshold_returns_none(self):
        result = check_risk_alert("AAPL", 0.5, "bull")
        assert result is None

    def test_at_high_threshold_returns_warning(self):
        result = check_risk_alert("AAPL", HIGH_RISK_THRESHOLD, "bull")
        assert result is not None
        assert result.level == "WARNING"

    def test_above_critical_threshold_returns_critical(self):
        result = check_risk_alert("AAPL", CRITICAL_RISK_THRESHOLD, "bear")
        assert result is not None
        assert result.level == "CRITICAL"

    def test_alert_contains_ticker(self):
        result = check_risk_alert("TSLA", HIGH_RISK_THRESHOLD, "neutral")
        assert "TSLA" in result.message

    def test_alert_contains_regime(self):
        result = check_risk_alert("TSLA", HIGH_RISK_THRESHOLD, "bull")
        assert "bull" in result.message

    def test_alert_context_has_risk_score(self):
        result = check_risk_alert("AAPL", CRITICAL_RISK_THRESHOLD, "bear")
        assert result.context["risk_score"] == CRITICAL_RISK_THRESHOLD

    def test_alert_triggered_at_is_string(self):
        result = check_risk_alert("AAPL", CRITICAL_RISK_THRESHOLD, "bear")
        assert isinstance(result.triggered_at, str)

    def test_zero_risk_returns_none(self):
        result = check_risk_alert("AAPL", 0.0, "bull")
        assert result is None

    @pytest.mark.parametrize("score", [0.0, 0.3, 0.74])
    def test_safe_scores_return_none(self, score):
        result = check_risk_alert("BTC", score, "neutral")
        assert result is None

    @pytest.mark.parametrize("score", [HIGH_RISK_THRESHOLD, 0.80, CRITICAL_RISK_THRESHOLD, 0.99])
    def test_breach_scores_return_alert(self, score):
        result = check_risk_alert("BTC", score, "neutral")
        assert result is not None


class TestCheckDriftAlert:
    def test_no_drift_returns_none(self):
        result = check_drift_alert("feature_x", 0.5)
        assert result is None

    def test_p_value_above_threshold_returns_none(self):
        result = check_drift_alert("feature_x", 0.1)
        assert result is None

    def test_p_value_below_005_returns_warning(self):
        result = check_drift_alert("feature_x", 0.03)
        assert result is not None
        assert result.level == "WARNING"

    def test_p_value_below_001_returns_critical(self):
        result = check_drift_alert("feature_x", 0.005)
        assert result is not None
        assert result.level == "CRITICAL"

    def test_alert_contains_feature_name(self):
        result = check_drift_alert("my_feature", 0.001)
        assert "my_feature" in result.message

    def test_alert_context_has_p_value(self):
        result = check_drift_alert("feat", 0.005)
        assert result.context["p_value"] == pytest.approx(0.005)

    def test_exactly_at_005_threshold_returns_none(self):
        result = check_drift_alert("feat", 0.05)
        assert result is None

    @pytest.mark.parametrize("p", [0.06, 0.1, 0.5, 0.99])
    def test_high_p_values_no_alert(self, p):
        result = check_drift_alert("feat", p)
        assert result is None

    @pytest.mark.parametrize("p", [0.001, 0.009, 0.01, 0.04])
    def test_low_p_values_trigger_alert(self, p):
        result = check_drift_alert("feat", p)
        assert result is not None
