"""Extended tests for social-pulse health module."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


def test_health_status_dataclass_fields():
    """HealthStatus dataclass stores all required fields."""
    from app.health import HealthStatus

    hs = HealthStatus(
        status="ok",
        model_loaded=True,
        db_reachable=True,
        model_version="1.0.0",
        uptime_seconds=42.5,
    )
    assert hs.status == "ok"
    assert hs.model_loaded is True
    assert hs.db_reachable is True
    assert hs.model_version == "1.0.0"
    assert hs.uptime_seconds == pytest.approx(42.5)
    assert hs.checks == {}


def test_health_status_to_dict():
    """HealthStatus.to_dict returns a JSON-serialisable dict."""
    from app.health import HealthStatus

    hs = HealthStatus(
        status="degraded",
        model_loaded=False,
        db_reachable=True,
        model_version="1.0.0",
        uptime_seconds=10.0,
        checks={"db": True, "model": False},
    )
    d = hs.to_dict()
    assert d["status"] == "degraded"
    assert d["model_loaded"] is False
    assert d["db_reachable"] is True
    assert d["checks"]["model"] is False


def test_check_db_success():
    """check_db returns True when the database query succeeds."""
    from app.health import check_db

    db = MagicMock()
    db.execute.return_value = MagicMock()
    result = check_db(db)
    assert result is True


def test_check_db_failure():
    """check_db returns False when the database query raises an exception."""
    from app.health import check_db

    db = MagicMock()
    db.execute.side_effect = Exception("DB connection failed")
    result = check_db(db)
    assert result is False


def test_build_health_status_model_loaded():
    """build_health_status returns 'ok' when model loaded and DB reachable."""
    from app.health import build_health_status

    db = MagicMock()
    db.execute.return_value = MagicMock()
    hs = build_health_status(db=db, model_loaded=True, model_version="1.0.0")
    assert hs.status == "ok"
    assert hs.model_loaded is True


def test_build_health_status_model_not_loaded():
    """build_health_status returns 'degraded' when model is not loaded."""
    from app.health import build_health_status

    db = MagicMock()
    db.execute.return_value = MagicMock()
    hs = build_health_status(db=db, model_loaded=False, model_version="")
    assert hs.status == "degraded"
    assert hs.model_loaded is False


def test_build_health_status_db_unreachable():
    """build_health_status returns 'degraded' when DB is unreachable."""
    from app.health import build_health_status

    db = MagicMock()
    db.execute.side_effect = Exception("unreachable")
    hs = build_health_status(db=db, model_loaded=True, model_version="1.0.0")
    assert hs.status == "degraded"
    assert hs.db_reachable is False


def test_health_status_uptime_rounded():
    """HealthStatus.to_dict rounds uptime_seconds to 2 decimal places."""
    from app.health import HealthStatus

    hs = HealthStatus(
        status="ok",
        model_loaded=True,
        db_reachable=True,
        model_version="1.0.0",
        uptime_seconds=1.23456789,
    )
    d = hs.to_dict()
    assert d["uptime_seconds"] == pytest.approx(1.23, abs=0.01)


def test_health_status_checks_key():
    """build_health_status populates model and database check keys."""
    from app.health import build_health_status

    db = MagicMock()
    db.execute.return_value = MagicMock()
    hs = build_health_status(db=db, model_loaded=True, model_version="1.0.0")
    assert "model" in hs.checks
    assert "database" in hs.checks


def test_health_status_uptime_non_negative():
    """build_health_status returns non-negative uptime_seconds."""
    from app.health import build_health_status

    db = MagicMock()
    db.execute.return_value = MagicMock()
    hs = build_health_status(db=db, model_loaded=True, model_version="1.0.0")
    assert hs.uptime_seconds >= 0.0
