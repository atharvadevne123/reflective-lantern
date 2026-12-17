"""Extended tests for app.config_manager – layering, env override, coercion."""

from __future__ import annotations

import pytest

from app.config_manager import ConfigError, ConfigManager


class TestConfigManagerLoad:
    def test_load_stores_defaults(self) -> None:
        cm = ConfigManager()
        cm.load({"key": "value"})
        assert cm.get("key") == "value"

    def test_load_does_not_overwrite_existing(self) -> None:
        cm = ConfigManager()
        cm.set("key", "original")
        cm.load({"key": "new"})
        assert cm.get("key") == "original"

    def test_all_returns_snapshot(self) -> None:
        cm = ConfigManager()
        cm.load({"a": 1, "b": 2})
        snapshot = cm.all()
        assert snapshot["a"] == 1
        assert snapshot["b"] == 2

    def test_reset_clears_all(self) -> None:
        cm = ConfigManager()
        cm.set("x", 99)
        cm.reset()
        assert cm.get("x") is None


class TestConfigManagerGet:
    def test_missing_key_returns_default(self) -> None:
        cm = ConfigManager()
        assert cm.get("nope", default="fallback") == "fallback"

    def test_set_then_get(self) -> None:
        cm = ConfigManager()
        cm.set("port", 8080)
        assert cm.get("port") == 8080

    def test_env_override_takes_priority(self, monkeypatch) -> None:
        monkeypatch.setenv("APP__PORT", "9090")
        cm = ConfigManager(env_prefix="APP")
        cm.set("port", 8080)
        assert cm.get("port") == "9090"

    def test_env_override_with_type_coercion(self, monkeypatch) -> None:
        monkeypatch.setenv("APP__WORKERS", "4")
        cm = ConfigManager(env_prefix="APP")
        result = cm.get("workers", type_hint=int)
        assert result == 4

    def test_env_bad_coercion_raises_config_error(self, monkeypatch) -> None:
        monkeypatch.setenv("APP__WORKERS", "not_a_number")
        cm = ConfigManager(env_prefix="APP")
        with pytest.raises(ConfigError):
            cm.get("workers", type_hint=int)


class TestConfigManagerRequire:
    def test_require_present_key(self) -> None:
        cm = ConfigManager()
        cm.set("secret", "abc")
        assert cm.require("secret") == "abc"

    def test_require_missing_raises(self) -> None:
        cm = ConfigManager()
        with pytest.raises(ConfigError):
            cm.require("missing_key")

    @pytest.mark.parametrize("prefix", ["APP", "MYAPP", "SVC"])
    def test_different_env_prefixes(self, prefix: str, monkeypatch) -> None:
        env_key = f"{prefix}__MYVAL"
        monkeypatch.setenv(env_key, "hello")
        cm = ConfigManager(env_prefix=prefix)
        assert cm.get("myval") == "hello"
