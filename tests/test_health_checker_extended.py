"""Extended tests for health_checker module."""

from __future__ import annotations

import pytest

from app.health_checker import (
    CheckResult,
    HealthChecker,
    HealthReport,
    HealthStatus,
)


def _healthy_check(name: str) -> CheckResult:
    return CheckResult(name=name, status=HealthStatus.HEALTHY, message="ok")


def _degraded_check(name: str) -> CheckResult:
    return CheckResult(name=name, status=HealthStatus.DEGRADED, message="slow")


def _unhealthy_check(name: str) -> CheckResult:
    return CheckResult(name=name, status=HealthStatus.UNHEALTHY, message="down")


def test_health_status_values() -> None:
    assert HealthStatus.HEALTHY == "healthy"
    assert HealthStatus.DEGRADED == "degraded"
    assert HealthStatus.UNHEALTHY == "unhealthy"


def test_check_result_to_dict() -> None:
    result = CheckResult(name="db", status=HealthStatus.HEALTHY, message="ok", duration_ms=5.5)
    d = result.to_dict()
    assert d["name"] == "db"
    assert d["status"] == "healthy"
    assert d["duration_ms"] == 5.5


def test_health_checker_register_and_run() -> None:
    checker = HealthChecker()
    checker.register("db", lambda: _healthy_check("db"))
    result = checker.run("db")
    assert result.status == HealthStatus.HEALTHY


def test_health_checker_run_unknown() -> None:
    checker = HealthChecker()
    with pytest.raises(KeyError):
        checker.run("nonexistent")


def test_health_checker_exception_captured() -> None:
    checker = HealthChecker()

    def failing() -> CheckResult:
        raise ConnectionError("connection refused")

    checker.register("failing", failing)
    result = checker.run("failing")
    assert result.status == HealthStatus.UNHEALTHY
    assert "connection refused" in result.message


def test_health_checker_run_all_healthy() -> None:
    checker = HealthChecker()
    checker.register("a", lambda: _healthy_check("a"))
    checker.register("b", lambda: _healthy_check("b"))
    report = checker.run_all()
    assert report.overall_status == HealthStatus.HEALTHY
    assert report.healthy_count == 2
    assert report.unhealthy_count == 0


def test_health_checker_run_all_degraded() -> None:
    checker = HealthChecker()
    checker.register("a", lambda: _healthy_check("a"))
    checker.register("b", lambda: _degraded_check("b"))
    report = checker.run_all()
    assert report.overall_status == HealthStatus.DEGRADED


def test_health_checker_run_all_unhealthy() -> None:
    checker = HealthChecker()
    checker.register("a", lambda: _healthy_check("a"))
    checker.register("b", lambda: _unhealthy_check("b"))
    report = checker.run_all()
    assert report.overall_status == HealthStatus.UNHEALTHY


def test_health_checker_registered_names() -> None:
    checker = HealthChecker()
    checker.register("z", lambda: _healthy_check("z"))
    checker.register("a", lambda: _healthy_check("a"))
    names = checker.registered_names()
    assert names == ["a", "z"]


def test_health_report_empty() -> None:
    report = HealthReport(results=[])
    assert report.overall_status == HealthStatus.HEALTHY
    assert report.healthy_count == 0
    assert report.unhealthy_count == 0


def test_health_report_to_dict() -> None:
    report = HealthReport(results=[_healthy_check("x")])
    d = report.to_dict()
    assert "overall_status" in d
    assert "checks" in d
    assert len(d["checks"]) == 1


def test_health_checker_duration_set() -> None:
    checker = HealthChecker()
    checker.register("timer", lambda: _healthy_check("timer"))
    result = checker.run("timer")
    assert result.duration_ms >= 0.0
