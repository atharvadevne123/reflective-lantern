"""Extended tests for app/alerting.py – AlertManager, AlertRule, count_by_severity."""

from __future__ import annotations

import pytest

from app.alerting import Alert, AlertManager, AlertRule, Severity, count_by_severity


def _make_manager() -> AlertManager:
    return AlertManager()


def _make_rule(
    name: str = "cpu_high",
    metric: str = "cpu",
    threshold: float = 80.0,
    severity: Severity = Severity.WARNING,
    comparison: str = ">",
) -> AlertRule:
    return AlertRule(name=name, metric=metric, threshold=threshold, severity=severity, comparison=comparison)


class TestAlertManagerAddRemove:
    def test_add_rule_increases_len(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule())
        assert len(mgr) == 1

    def test_add_duplicate_replaces(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule())
        mgr.add_rule(_make_rule(threshold=90.0))  # same name
        assert len(mgr) == 1

    def test_remove_existing_rule(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule())
        removed = mgr.remove_rule("cpu_high")
        assert removed is True
        assert len(mgr) == 0

    def test_remove_nonexistent_returns_false(self) -> None:
        mgr = _make_manager()
        assert mgr.remove_rule("missing") is False

    def test_contains_check(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule())
        assert "cpu_high" in mgr
        assert "other" not in mgr


class TestAlertManagerEvaluate:
    def test_no_alert_below_threshold(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule(threshold=80.0))
        alerts = mgr.evaluate_all({"cpu": 70.0})
        assert alerts == []

    def test_alert_above_threshold(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule(threshold=80.0))
        alerts = mgr.evaluate_all({"cpu": 90.0})
        assert len(alerts) == 1
        assert alerts[0].name == "cpu_high"

    def test_handler_called_on_alert(self) -> None:
        fired: list[Alert] = []
        mgr = AlertManager(handlers=[fired.append])
        mgr.add_rule(_make_rule(threshold=80.0))
        mgr.evaluate_all({"cpu": 90.0})
        assert len(fired) == 1

    def test_history_records_alert(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule(threshold=80.0))
        mgr.evaluate_all({"cpu": 90.0})
        history = mgr.history() if callable(mgr.history) else mgr.history
        assert len(history) == 1

    def test_clear_history(self) -> None:
        mgr = _make_manager()
        mgr.add_rule(_make_rule(threshold=80.0))
        mgr.evaluate_all({"cpu": 90.0})
        mgr.clear_history()
        history = mgr.history() if callable(mgr.history) else mgr.history
        assert history == []


class TestCountBySeverity:
    def _make_alert(self, severity: Severity) -> Alert:
        return Alert(
            name="x", metric="m", value=1.0, threshold=0.0, severity=severity, message=""
        )

    def test_empty_list(self) -> None:
        result = count_by_severity([])
        assert result == {} or all(v == 0 for v in result.values())

    def test_counts_critical(self) -> None:
        alerts = [self._make_alert(Severity.CRITICAL), self._make_alert(Severity.CRITICAL)]
        result = count_by_severity(alerts)
        assert result.get("CRITICAL", 0) == 2 or result.get("critical", 0) == 2

    def test_mixed_severities(self) -> None:
        alerts = [
            self._make_alert(Severity.WARNING),
            self._make_alert(Severity.CRITICAL),
            self._make_alert(Severity.WARNING),
        ]
        result = count_by_severity(alerts)
        total = sum(result.values())
        assert total == 3
