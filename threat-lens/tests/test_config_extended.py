"""Extended tests for threat-lens Settings configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings, get_settings


class TestSettingsDefaults:
    def test_default_database_url_sqlite(self):
        s = get_settings()
        assert "sqlite" in s.database_url

    def test_is_postgres_false_for_sqlite(self):
        s = get_settings()
        assert s.is_postgres() is False

    def test_default_log_level_info(self):
        s = get_settings()
        assert s.log_level == "INFO"

    def test_default_drift_threshold(self):
        s = get_settings()
        assert s.drift_threshold == pytest.approx(0.05)

    def test_default_reference_window(self):
        s = get_settings()
        assert s.reference_window == 500

    def test_default_rate_limit_per_minute(self):
        s = get_settings()
        assert s.rate_limit_per_minute == 120

    def test_default_max_batch_size(self):
        s = get_settings()
        assert s.max_batch_size == 100

    def test_default_api_port(self):
        s = get_settings()
        assert s.api_port == 8000

    def test_model_path_is_path(self):
        s = get_settings()
        assert isinstance(s.model_path, Path)

    def test_metrics_path_is_path(self):
        s = get_settings()
        assert isinstance(s.metrics_path, Path)


class TestSettingsEnvOverrides:
    def test_database_url_override(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/threat_db")
        s = get_settings()
        assert s.database_url == "postgresql://localhost/threat_db"

    def test_is_postgres_true(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/threat_db")
        s = get_settings()
        assert s.is_postgres() is True

    def test_log_level_override_uppercased(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "debug")
        s = get_settings()
        assert s.log_level == "DEBUG"

    def test_drift_threshold_override(self, monkeypatch):
        monkeypatch.setenv("DRIFT_THRESHOLD", "0.01")
        s = get_settings()
        assert s.drift_threshold == pytest.approx(0.01)

    def test_reference_window_override(self, monkeypatch):
        monkeypatch.setenv("REFERENCE_WINDOW", "1000")
        s = get_settings()
        assert s.reference_window == 1000

    def test_rate_limit_override(self, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
        s = get_settings()
        assert s.rate_limit_per_minute == 60

    def test_max_batch_size_override(self, monkeypatch):
        monkeypatch.setenv("MAX_BATCH_SIZE", "50")
        s = get_settings()
        assert s.max_batch_size == 50

    def test_api_port_override(self, monkeypatch):
        monkeypatch.setenv("API_PORT", "9000")
        s = get_settings()
        assert s.api_port == 9000

    def test_invalid_float_uses_default(self, monkeypatch):
        monkeypatch.setenv("DRIFT_THRESHOLD", "nope")
        s = get_settings()
        assert s.drift_threshold == pytest.approx(0.05)

    def test_invalid_int_uses_default(self, monkeypatch):
        monkeypatch.setenv("MAX_BATCH_SIZE", "not_int")
        s = get_settings()
        assert s.max_batch_size == 100


class TestSettingsFrozen:
    def test_frozen_raises_on_set(self):
        s = Settings()
        with pytest.raises((AttributeError, TypeError)):
            s.log_level = "DEBUG"

    def test_get_settings_returns_settings(self):
        result = get_settings()
        assert isinstance(result, Settings)

    @pytest.mark.parametrize("attr", ["database_url", "log_level", "api_port", "drift_threshold"])
    def test_attributes_accessible(self, attr):
        s = get_settings()
        assert hasattr(s, attr)
