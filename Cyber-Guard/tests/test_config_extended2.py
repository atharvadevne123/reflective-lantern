"""Extended tests for Cyber-Guard Settings configuration."""

from __future__ import annotations

import os

import pytest

from app.config import Settings, get_settings


class TestSettingsDefaults:
    def test_default_database_url_sqlite(self):
        s = get_settings()
        assert "sqlite" in s.database_url

    def test_is_sqlite_default(self):
        s = get_settings()
        assert s.is_sqlite() is True

    def test_default_log_level_info(self):
        s = get_settings()
        assert s.log_level == "INFO"

    def test_default_drift_p_threshold(self):
        s = get_settings()
        assert s.drift_p_threshold == pytest.approx(0.05)

    def test_default_reference_window_days(self):
        s = get_settings()
        assert s.reference_window_days == 7

    def test_default_rate_limit_per_minute(self):
        s = get_settings()
        assert s.rate_limit_per_minute == 120

    def test_default_retrain_accuracy_floor(self):
        s = get_settings()
        assert s.retrain_accuracy_floor == pytest.approx(0.70)

    def test_default_api_version(self):
        s = get_settings()
        assert s.api_version == "1.0.0"


class TestSettingsEnvOverrides:
    def test_database_url_override(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/testdb")
        s = get_settings()
        assert s.database_url == "postgresql://localhost/testdb"

    def test_is_sqlite_false_for_postgres(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/testdb")
        s = get_settings()
        assert s.is_sqlite() is False

    def test_log_level_override(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        s = get_settings()
        assert s.log_level == "DEBUG"

    def test_drift_p_threshold_override(self, monkeypatch):
        monkeypatch.setenv("DRIFT_P_THRESHOLD", "0.01")
        s = get_settings()
        assert s.drift_p_threshold == pytest.approx(0.01)

    def test_reference_window_days_override(self, monkeypatch):
        monkeypatch.setenv("REFERENCE_WINDOW_DAYS", "14")
        s = get_settings()
        assert s.reference_window_days == 14

    def test_rate_limit_per_minute_override(self, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
        s = get_settings()
        assert s.rate_limit_per_minute == 60

    def test_retrain_accuracy_floor_override(self, monkeypatch):
        monkeypatch.setenv("RETRAIN_ACCURACY_FLOOR", "0.85")
        s = get_settings()
        assert s.retrain_accuracy_floor == pytest.approx(0.85)

    def test_api_version_override(self, monkeypatch):
        monkeypatch.setenv("API_VERSION", "2.0.0")
        s = get_settings()
        assert s.api_version == "2.0.0"

    def test_invalid_float_uses_default(self, monkeypatch):
        monkeypatch.setenv("DRIFT_P_THRESHOLD", "not_a_float")
        s = get_settings()
        assert s.drift_p_threshold == pytest.approx(0.05)

    def test_invalid_int_uses_default(self, monkeypatch):
        monkeypatch.setenv("REFERENCE_WINDOW_DAYS", "bad_int")
        s = get_settings()
        assert s.reference_window_days == 7


class TestSettingsFrozen:
    def test_settings_is_frozen(self):
        s = Settings()
        with pytest.raises((AttributeError, TypeError)):
            s.log_level = "DEBUG"

    def test_get_settings_returns_settings(self):
        s = get_settings()
        assert isinstance(s, Settings)

    def test_multiple_calls_independent(self):
        s1 = get_settings()
        s2 = get_settings()
        assert s1.drift_p_threshold == s2.drift_p_threshold
