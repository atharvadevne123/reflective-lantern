"""Extended tests for app.config – Settings defaults and env override behaviour."""

from __future__ import annotations

from app.config import Settings, get_settings


class TestSettingsDefaults:
    def test_database_url_default_is_sqlite(self) -> None:
        s = Settings()
        assert "sqlite" in s.database_url or s.database_url.startswith("sqlite")

    def test_log_level_default(self) -> None:
        s = Settings()
        assert s.log_level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

    def test_rate_limit_positive(self) -> None:
        s = Settings()
        assert s.rate_limit_per_minute > 0

    def test_model_version_non_empty(self) -> None:
        s = Settings()
        assert len(s.model_version) > 0

    def test_drift_window_positive(self) -> None:
        s = Settings()
        assert s.drift_window > 0


class TestSettingsEnvOverride:
    def test_database_url_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@host/db")
        s = Settings()
        assert "postgresql" in s.database_url

    def test_rate_limit_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "30")
        s = Settings()
        assert s.rate_limit_per_minute == 30

    def test_log_level_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        s = Settings()
        assert s.log_level == "DEBUG"


class TestSettingsMethods:
    def test_is_postgres_false_for_sqlite(self) -> None:
        s = Settings()
        if "sqlite" in s.database_url:
            assert s.is_postgres() is False

    def test_is_postgres_true_for_postgres_url(self, monkeypatch) -> None:
        monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/db")
        s = Settings()
        assert s.is_postgres() is True

    def test_cors_origins_list_returns_list(self) -> None:
        s = Settings()
        result = s.cors_origins_list()
        assert isinstance(result, list)


class TestGetSettings:
    def test_get_settings_returns_settings_instance(self) -> None:
        s = get_settings()
        assert isinstance(s, Settings)

    def test_get_settings_cached(self) -> None:
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
