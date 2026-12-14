"""Extended tests for social-pulse config module."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest


def test_settings_default_database_url():
    """Settings uses sqlite default when DATABASE_URL is unset."""
    from app.config import Settings, reset_settings

    reset_settings()
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("DATABASE_URL", None)
        s = Settings()
    assert "sqlite" in s.database_url


def test_settings_custom_database_url():
    """Settings reads DATABASE_URL from environment."""
    from app.config import Settings, reset_settings

    reset_settings()
    url = "postgresql://user:pass@localhost/db"
    with patch.dict(os.environ, {"DATABASE_URL": url}):
        s = Settings()
    assert s.database_url == url


def test_settings_default_rate_limit():
    """Settings uses rate_limit=60 by default."""
    from app.config import Settings

    s = Settings()
    assert s.rate_limit == 60


def test_settings_custom_rate_limit():
    """Settings reads RATE_LIMIT from environment."""
    from app.config import Settings

    with patch.dict(os.environ, {"RATE_LIMIT": "120"}):
        s = Settings()
    assert s.rate_limit == 120


def test_settings_drift_threshold_default():
    """Settings defaults drift_threshold to 0.05."""
    from app.config import Settings

    s = Settings()
    assert s.drift_threshold == pytest.approx(0.05)


def test_get_settings_singleton():
    """get_settings returns the same instance on repeated calls."""
    from app.config import get_settings, reset_settings

    reset_settings()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_reset_settings_clears_singleton():
    """reset_settings forces a new Settings instance on next get_settings call."""
    from app.config import get_settings, reset_settings

    reset_settings()
    s1 = get_settings()
    reset_settings()
    s2 = get_settings()
    assert s1 is not s2


def test_is_valid_model_version_valid():
    """is_valid_model_version returns True for semver strings."""
    from app.config import is_valid_model_version

    assert is_valid_model_version("1.0.0") is True
    assert is_valid_model_version("2.14.3") is True
    assert is_valid_model_version("0.0.1") is True


def test_is_valid_model_version_invalid():
    """is_valid_model_version returns False for non-semver strings."""
    from app.config import is_valid_model_version

    assert is_valid_model_version("1.0") is False
    assert is_valid_model_version("v1.0.0") is False
    assert is_valid_model_version("latest") is False
    assert is_valid_model_version("") is False


def test_settings_tfidf_max_features_default():
    """Settings uses tfidf_max_features=200 by default."""
    from app.config import Settings

    s = Settings()
    assert s.tfidf_max_features == 200


def test_settings_log_level_default():
    """Settings defaults log level to INFO."""
    from app.config import Settings

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LOG_LEVEL", None)
        s = Settings()
    assert s.log_level == "INFO"
