"""Extended tests for suite-cast application configuration."""

from __future__ import annotations

import pytest

from app.config import Settings


class TestSettings:
    def test_default_database_url_sqlite(self):
        s = Settings()
        assert "sqlite" in s.database_url

    def test_default_model_version(self):
        s = Settings()
        assert s.model_version == "1.0.0"

    def test_default_base_room_rate(self):
        s = Settings()
        assert s.base_room_rate == pytest.approx(150.0)

    def test_default_rate_limit(self):
        s = Settings()
        assert s.rate_limit_per_minute == 60

    def test_api_prefix_v1(self):
        s = Settings()
        assert s.api_prefix == "/api/v1"

    def test_default_log_level(self):
        s = Settings()
        assert s.log_level == "INFO"

    def test_default_environment(self):
        s = Settings()
        assert s.environment == "development"

    def test_database_url_from_env(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/test")
        s = Settings()
        assert s.database_url == "postgresql://localhost/test"

    def test_model_version_from_env(self, monkeypatch):
        monkeypatch.setenv("MODEL_VERSION", "2.5.0")
        s = Settings()
        assert s.model_version == "2.5.0"

    def test_base_room_rate_from_env(self, monkeypatch):
        monkeypatch.setenv("BASE_ROOM_RATE", "200.0")
        s = Settings()
        assert s.base_room_rate == pytest.approx(200.0)

    def test_rate_limit_from_env(self, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "120")
        s = Settings()
        assert s.rate_limit_per_minute == 120

    def test_log_level_from_env(self, monkeypatch):
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        s = Settings()
        assert s.log_level == "DEBUG"

    def test_environment_from_env(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = Settings()
        assert s.environment == "production"

    def test_rate_limit_is_int(self):
        s = Settings()
        assert isinstance(s.rate_limit_per_minute, int)

    def test_base_room_rate_is_float(self):
        s = Settings()
        assert isinstance(s.base_room_rate, float)

    def test_independent_instances(self):
        s1 = Settings()
        s2 = Settings()
        assert s1.model_version == s2.model_version
