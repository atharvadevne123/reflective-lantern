"""Extended tests for signal-forge app/alerting.py (batch 3)."""

from __future__ import annotations

import pytest

from app.alerting import (
    CRITICAL_RISK_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    Alert,
    check_drift_alert,
    check_risk_alert,
)


class TestCheckRiskAlert:
    def test_below_threshold_returns_none(self) -> None:
        assert check_risk_alert("AAPL", 0.5, "bull") is None

    def test_high_risk_returns_warning(self) -> None:
        alert = check_risk_alert("AAPL", 0.80, "bear")
        assert alert is not None
        assert alert.level == "WARNING"

    def test_critical_risk_returns_critical(self) -> None:
        alert = check_risk_alert("AAPL", 0.95, "bear")
        assert alert is not None
        assert alert.level == "CRITICAL"

    def test_alert_contains_ticker(self) -> None:
        alert = check_risk_alert("TSLA", 0.80, "sideways")
        assert alert is not None
        assert "TSLA" in alert.message

    def test_alert_contains_regime(self) -> None:
        alert = check_risk_alert("TSLA", 0.80, "bear")
        assert alert is not None
        assert "bear" in alert.message

    def test_alert_has_triggered_at(self) -> None:
        alert = check_risk_alert("AAPL", 0.80, "bull")
        assert alert is not None
        assert isinstance(alert.triggered_at, str)
        assert len(alert.triggered_at) > 0

    def test_alert_context_has_all_keys(self) -> None:
        alert = check_risk_alert("AAPL", 0.80, "bull")
        assert alert is not None
        for key in ("ticker", "risk_score", "regime"):
            assert key in alert.context

    def test_exact_high_threshold_triggers(self) -> None:
        alert = check_risk_alert("AAPL", HIGH_RISK_THRESHOLD, "bull")
        assert alert is not None

    def test_exact_critical_threshold_triggers_critical(self) -> None:
        alert = check_risk_alert("AAPL", CRITICAL_RISK_THRESHOLD, "bull")
        assert alert is not None
        assert alert.level == "CRITICAL"

    def test_just_below_threshold_returns_none(self) -> None:
        assert check_risk_alert("AAPL", HIGH_RISK_THRESHOLD - 0.01, "bull") is None

    @pytest.mark.parametrize(
        "score,expected_level",
        [
            (0.74, None),
            (0.75, "WARNING"),
            (0.89, "WARNING"),
            (0.90, "CRITICAL"),
            (1.00, "CRITICAL"),
        ],
    )
    def test_risk_score_to_level_mapping(
        self, score: float, expected_level: str | None
    ) -> None:
        result = check_risk_alert("X", score, "regime")
        if expected_level is None:
            assert result is None
        else:
            assert result is not None
            assert result.level == expected_level


class TestCheckDriftAlert:
    def test_no_drift_returns_none(self) -> None:
        assert check_drift_alert("feature_a", 0.10) is None

    def test_warning_drift(self) -> None:
        alert = check_drift_alert("feature_a", 0.03)
        assert alert is not None
        assert alert.level == "WARNING"

    def test_critical_drift(self) -> None:
        alert = check_drift_alert("feature_a", 0.005)
        assert alert is not None
        assert alert.level == "CRITICAL"

    def test_alert_contains_feature_name(self) -> None:
        alert = check_drift_alert("income", 0.03)
        assert alert is not None
        assert "income" in alert.message

    def test_context_has_p_value(self) -> None:
        alert = check_drift_alert("x", 0.03)
        assert alert is not None
        assert "p_value" in alert.context

    def test_exact_p_01_boundary_critical(self) -> None:
        alert = check_drift_alert("x", 0.01)
        assert alert is not None
        assert alert.level == "CRITICAL"

    def test_exact_p_05_boundary_no_alert(self) -> None:
        assert check_drift_alert("x", 0.05) is None

    @pytest.mark.parametrize(
        "p_value,expected_level",
        [
            (0.001, "CRITICAL"),
            (0.009, "CRITICAL"),
            (0.01, "CRITICAL"),
            (0.02, "WARNING"),
            (0.049, "WARNING"),
            (0.05, None),
            (0.10, None),
        ],
    )
    def test_p_value_to_level_mapping(
        self, p_value: float, expected_level: str | None
    ) -> None:
        result = check_drift_alert("feat", p_value)
        if expected_level is None:
            assert result is None
        else:
            assert result is not None
            assert result.level == expected_level


class TestAlertDataclass:
    def test_alert_instantiation(self) -> None:
        alert = Alert(level="WARNING", message="msg", context={}, triggered_at="2026-01-01")
        assert alert.level == "WARNING"
        assert alert.message == "msg"

    def test_context_stored(self) -> None:
        ctx = {"key": "value"}
        alert = Alert(level="INFO", message="msg", context=ctx, triggered_at="2026-01-01")
        assert alert.context == ctx
