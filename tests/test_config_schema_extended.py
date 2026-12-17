"""Extended tests for app.config_schema – env helpers and ConfigSchema."""

from __future__ import annotations

import pytest

from app.config_schema import ConfigSchema, env_bool, env_float, env_int, env_str, load_from_env


class TestEnvBool:
    @pytest.mark.parametrize("val", ["1", "true", "True", "TRUE", "yes", "on"])
    def test_truthy_strings(self, monkeypatch, val: str) -> None:
        monkeypatch.setenv("TEST_FLAG", val)
        assert env_bool("TEST_FLAG") is True

    @pytest.mark.parametrize("val", ["0", "false", "no", "off", ""])
    def test_falsy_strings(self, monkeypatch, val: str) -> None:
        monkeypatch.setenv("TEST_FLAG", val)
        assert env_bool("TEST_FLAG") is False

    def test_missing_key_returns_default(self, monkeypatch) -> None:
        monkeypatch.delenv("MISSING_FLAG", raising=False)
        assert env_bool("MISSING_FLAG", default=True) is True


class TestEnvInt:
    def test_reads_integer(self, monkeypatch) -> None:
        monkeypatch.setenv("MY_INT", "42")
        assert env_int("MY_INT") == 42

    def test_missing_returns_default(self, monkeypatch) -> None:
        monkeypatch.delenv("MY_INT", raising=False)
        assert env_int("MY_INT", default=99) == 99

    def test_negative_integer(self, monkeypatch) -> None:
        monkeypatch.setenv("MY_INT", "-5")
        assert env_int("MY_INT") == -5


class TestEnvFloat:
    def test_reads_float(self, monkeypatch) -> None:
        monkeypatch.setenv("MY_FLOAT", "3.14")
        assert env_float("MY_FLOAT") == pytest.approx(3.14)

    def test_missing_returns_default(self, monkeypatch) -> None:
        monkeypatch.delenv("MY_FLOAT", raising=False)
        assert env_float("MY_FLOAT", default=1.5) == pytest.approx(1.5)


class TestEnvStr:
    def test_reads_string(self, monkeypatch) -> None:
        monkeypatch.setenv("MY_STR", "hello")
        assert env_str("MY_STR") == "hello"

    def test_missing_returns_default(self, monkeypatch) -> None:
        monkeypatch.delenv("MY_STR", raising=False)
        assert env_str("MY_STR", default="world") == "world"


class TestConfigSchemaAndLoadFromEnv:
    def test_config_schema_instance(self) -> None:
        cs = ConfigSchema(debug=False, log_level="INFO", max_workers=4)
        assert cs.log_level == "INFO"

    def test_load_from_env_returns_config_schema(self, monkeypatch) -> None:
        monkeypatch.setenv("APP_LOG_LEVEL", "DEBUG")
        cs = load_from_env(prefix="APP_")
        assert isinstance(cs, ConfigSchema)

    @pytest.mark.parametrize(
        "log_level",
        ["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    def test_valid_log_levels(self, log_level: str, monkeypatch) -> None:
        monkeypatch.setenv("APP_LOG_LEVEL", log_level)
        cs = load_from_env(prefix="APP_")
        assert cs.log_level == log_level

    def test_debug_false_by_default(self) -> None:
        cs = ConfigSchema()
        assert cs.debug is False

    def test_max_workers_positive(self) -> None:
        cs = ConfigSchema(max_workers=8)
        assert cs.max_workers == 8
