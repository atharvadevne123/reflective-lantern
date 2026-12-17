"""Extended tests for health_check module."""

from __future__ import annotations

from app.health_check import (
    CheckResult,
    HealthRegistry,
    HealthStatus,
    check,
    run_check,
)


def test_check_result_healthy() -> None:
    result = CheckResult(name="db", healthy=True, message="ok")
    assert result.healthy is True
    assert result.name == "db"


def test_check_result_unhealthy() -> None:
    result = CheckResult(name="cache", healthy=False, message="timeout")
    assert result.healthy is False


def test_health_registry_register_and_run() -> None:
    registry = HealthRegistry()
    registry.register("alive", lambda: CheckResult(name="alive", healthy=True))
    status = registry.run()
    assert status.healthy is True
    assert len(status.results) == 1


def test_health_registry_failed_check() -> None:
    registry = HealthRegistry()
    registry.register("bad", lambda: CheckResult(name="bad", healthy=False))
    status = registry.run()
    assert status.healthy is False
    assert len(status.failed) == 1


def test_health_registry_exception_isolation() -> None:
    registry = HealthRegistry()

    def boom() -> CheckResult:
        raise RuntimeError("crash")

    registry.register("crash", boom)
    status = registry.run()
    assert status.healthy is False
    assert "crash" in status.failed[0].name or "crash" in status.failed[0].message


def test_health_registry_unregister() -> None:
    registry = HealthRegistry()
    registry.register("x", lambda: CheckResult(name="x", healthy=True))
    assert len(registry) == 1
    registry.unregister("x")
    assert len(registry) == 0


def test_health_registry_unregister_missing_no_error() -> None:
    registry = HealthRegistry()
    registry.unregister("nonexistent")


def test_health_status_failed_property() -> None:
    status = HealthStatus(
        healthy=False,
        results=[
            CheckResult(name="a", healthy=True),
            CheckResult(name="b", healthy=False),
        ],
    )
    assert len(status.failed) == 1
    assert status.failed[0].name == "b"


def test_health_status_checks_alias() -> None:
    status = HealthStatus(healthy=True, results=[CheckResult(name="a", healthy=True)])
    assert status.checks is status.results


def test_check_decorator() -> None:
    registry = HealthRegistry()

    @check("my_check", registry=registry)
    def my_check() -> CheckResult:
        return CheckResult(name="my_check", healthy=True)

    assert len(registry) == 1
    status = registry.run()
    assert status.healthy is True


def test_run_check_success() -> None:
    result = run_check("test", lambda: CheckResult(name="test", healthy=True))
    assert result.healthy is True


def test_run_check_exception() -> None:
    def explode() -> CheckResult:
        raise ValueError("boom")

    result = run_check("explode", explode)
    assert result.healthy is False
    assert "boom" in result.message


def test_health_registry_multiple_checks_all_pass() -> None:
    registry = HealthRegistry()
    for i in range(5):
        name = f"check_{i}"
        registry.register(name, lambda n=name: CheckResult(name=n, healthy=True))
    status = registry.run()
    assert status.healthy is True
    assert len(status.results) == 5


def test_check_result_details() -> None:
    result = CheckResult(name="db", healthy=True, details={"latency_ms": 5})
    assert result.details["latency_ms"] == 5
