"""Tests for the health_checker module."""

from __future__ import annotations

import pytest

from app.health_checker import (
    CheckResult,
    HealthChecker,
    HealthReport,
    HealthStatus,
)

# ---------------------------------------------------------------------------
# CheckResult
# ---------------------------------------------------------------------------


def test_check_result_to_dict_keys() -> None:
    cr = CheckResult(name="db", status=HealthStatus.HEALTHY)
    d = cr.to_dict()
    assert set(d.keys()) == {"name", "status", "message", "duration_ms", "details"}


def test_check_result_to_dict_values() -> None:
    cr = CheckResult(name="cache", status=HealthStatus.DEGRADED, message="slow")
    d = cr.to_dict()
    assert d["status"] == "degraded"
    assert d["message"] == "slow"


# ---------------------------------------------------------------------------
# HealthReport
# ---------------------------------------------------------------------------


def test_health_report_overall_healthy_all_healthy() -> None:
    results = [
        CheckResult("a", HealthStatus.HEALTHY),
        CheckResult("b", HealthStatus.HEALTHY),
    ]
    report = HealthReport(results=results)
    assert report.overall_status == HealthStatus.HEALTHY


def test_health_report_overall_degraded_when_any_degraded() -> None:
    results = [
        CheckResult("a", HealthStatus.HEALTHY),
        CheckResult("b", HealthStatus.DEGRADED),
    ]
    report = HealthReport(results=results)
    assert report.overall_status == HealthStatus.DEGRADED


def test_health_report_overall_unhealthy_takes_priority() -> None:
    results = [
        CheckResult("a", HealthStatus.DEGRADED),
        CheckResult("b", HealthStatus.UNHEALTHY),
    ]
    report = HealthReport(results=results)
    assert report.overall_status == HealthStatus.UNHEALTHY


def test_health_report_empty_is_healthy() -> None:
    report = HealthReport(results=[])
    assert report.overall_status == HealthStatus.HEALTHY


def test_health_report_counts() -> None:
    results = [
        CheckResult("a", HealthStatus.HEALTHY),
        CheckResult("b", HealthStatus.UNHEALTHY),
        CheckResult("c", HealthStatus.HEALTHY),
    ]
    report = HealthReport(results=results)
    assert report.healthy_count == 2
    assert report.unhealthy_count == 1


def test_health_report_to_dict_keys() -> None:
    report = HealthReport()
    d = report.to_dict()
    assert set(d.keys()) == {"overall_status", "healthy_count", "unhealthy_count", "checks"}


# ---------------------------------------------------------------------------
# HealthChecker
# ---------------------------------------------------------------------------


@pytest.fixture()
def checker() -> HealthChecker:
    return HealthChecker()


def _healthy_check() -> CheckResult:
    return CheckResult(name="db", status=HealthStatus.HEALTHY)


def _degraded_check() -> CheckResult:
    return CheckResult(name="cache", status=HealthStatus.DEGRADED, message="latency high")


def _failing_check() -> CheckResult:
    raise RuntimeError("connection refused")


def test_checker_register_adds_name(checker) -> None:
    checker.register("db", _healthy_check)
    assert "db" in checker.registered_names()


def test_checker_run_returns_result(checker) -> None:
    checker.register("db", _healthy_check)
    result = checker.run("db")
    assert isinstance(result, CheckResult)
    assert result.status == HealthStatus.HEALTHY


def test_checker_run_unknown_raises(checker) -> None:
    with pytest.raises(KeyError, match="not registered"):
        checker.run("missing")


def test_checker_run_records_duration(checker) -> None:
    checker.register("db", _healthy_check)
    result = checker.run("db")
    assert result.duration_ms >= 0.0


def test_checker_run_catches_exception(checker) -> None:
    checker.register("failing", _failing_check)
    result = checker.run("failing")
    assert result.status == HealthStatus.UNHEALTHY
    assert "connection refused" in result.message


def test_checker_run_all_returns_health_report(checker) -> None:
    checker.register("db", _healthy_check)
    checker.register("cache", _degraded_check)
    report = checker.run_all()
    assert isinstance(report, HealthReport)
    assert len(report.results) == 2


def test_checker_run_all_overall_degraded(checker) -> None:
    checker.register("db", _healthy_check)
    checker.register("cache", _degraded_check)
    report = checker.run_all()
    assert report.overall_status == HealthStatus.DEGRADED


def test_checker_run_all_sorted_by_name(checker) -> None:
    checker.register("z_check", _healthy_check)
    checker.register("a_check", _healthy_check)
    report = checker.run_all()
    names = [r.name for r in report.results]
    assert names == sorted(names)


def test_checker_registered_names_sorted(checker) -> None:
    for n in ["z", "a", "m"]:
        checker.register(n, _healthy_check)
    assert checker.registered_names() == sorted(checker.registered_names())


def test_checker_run_all_empty_is_healthy(checker) -> None:
    report = checker.run_all()
    assert report.overall_status == HealthStatus.HEALTHY


@pytest.mark.parametrize(
    "status,expected_value",
    [
        (HealthStatus.HEALTHY, "healthy"),
        (HealthStatus.DEGRADED, "degraded"),
        (HealthStatus.UNHEALTHY, "unhealthy"),
    ],
)
def test_health_status_values(status: HealthStatus, expected_value: str) -> None:
    assert status.value == expected_value


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_health_report_overall_status_unhealthy_with_one_failed(checker) -> None:
    checker.register("fail", lambda: CheckResult("fail", HealthStatus.UNHEALTHY))
    report = checker.run_all()
    assert report.overall_status == HealthStatus.UNHEALTHY


def test_health_report_overall_status_degraded_no_unhealthy(checker) -> None:
    checker.register("degrade", lambda: CheckResult("degrade", HealthStatus.DEGRADED))
    report = checker.run_all()
    assert report.overall_status == HealthStatus.DEGRADED


def test_health_report_to_dict_has_checks_key(checker) -> None:
    checker.register("ok", lambda: CheckResult("ok", HealthStatus.HEALTHY))
    report = checker.run_all()
    d = report.to_dict()
    assert "checks" in d
    assert len(d["checks"]) >= 1


def test_health_report_healthy_count(checker) -> None:
    checker.register("ok1", lambda: CheckResult("ok1", HealthStatus.HEALTHY))
    checker.register("ok2", lambda: CheckResult("ok2", HealthStatus.HEALTHY))
    report = checker.run_all()
    assert report.healthy_count == 2
