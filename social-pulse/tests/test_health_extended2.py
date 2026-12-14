"""Extended tests for health module helpers."""

from __future__ import annotations

from app.health import HealthStatus, degraded_checks, is_healthy


def _make_status(status: str = "ok", model_loaded: bool = True, db_ok: bool = True) -> HealthStatus:
    checks = {"model": model_loaded, "database": db_ok}
    return HealthStatus(
        status=status,
        model_loaded=model_loaded,
        db_reachable=db_ok,
        model_version="1.0.0",
        uptime_seconds=10.0,
        checks=checks,
    )


def test_is_healthy_true_for_ok_status() -> None:
    status = _make_status(status="ok")
    assert is_healthy(status) is True


def test_is_healthy_false_for_degraded_status() -> None:
    status = _make_status(status="degraded")
    assert is_healthy(status) is False


def test_degraded_checks_empty_when_all_pass() -> None:
    status = _make_status()
    assert degraded_checks(status) == []


def test_degraded_checks_identifies_failed_check() -> None:
    status = _make_status(model_loaded=False, status="degraded")
    failed = degraded_checks(status)
    assert "model" in failed


def test_degraded_checks_multiple_failures() -> None:
    status = _make_status(model_loaded=False, db_ok=False, status="degraded")
    failed = degraded_checks(status)
    assert "model" in failed
    assert "database" in failed


def test_health_status_to_dict() -> None:
    status = _make_status()
    d = status.to_dict()
    assert d["status"] == "ok"
    assert d["model_loaded"] is True
    assert "uptime_seconds" in d


def test_health_status_uptime_rounded() -> None:
    status = _make_status()
    d = status.to_dict()
    assert isinstance(d["uptime_seconds"], float)


def test_is_healthy_with_no_checks() -> None:
    status = HealthStatus(
        status="ok",
        model_loaded=True,
        db_reachable=True,
        model_version="1.0.0",
        uptime_seconds=5.0,
        checks={},
    )
    assert is_healthy(status) is True
