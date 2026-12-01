"""Tests for the config_manager module."""

from __future__ import annotations

import pytest

from app.config_manager import ConfigError, ConfigManager, get_global_config

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def cfg() -> ConfigManager:
    return ConfigManager(env_prefix="TESTAPP")


# ---------------------------------------------------------------------------
# Basic get / set / load
# ---------------------------------------------------------------------------


def test_config_get_default_when_missing(cfg) -> None:
    assert cfg.get("unknown.key", default="fallback") == "fallback"


def test_config_get_none_default_when_missing(cfg) -> None:
    assert cfg.get("unknown.key") is None


def test_config_set_stores_value(cfg) -> None:
    cfg.set("db.host", "localhost")
    assert cfg.get("db.host") == "localhost"


def test_config_load_sets_defaults(cfg) -> None:
    cfg.load({"db.port": 5432, "debug": False})
    assert cfg.get("db.port") == 5432


def test_config_load_does_not_overwrite_existing(cfg) -> None:
    cfg.set("debug", True)
    cfg.load({"debug": False})
    assert cfg.get("debug") is True


def test_config_set_overwrites_load(cfg) -> None:
    cfg.load({"level": "info"})
    cfg.set("level", "debug")
    assert cfg.get("level") == "debug"


# ---------------------------------------------------------------------------
# Require
# ---------------------------------------------------------------------------


def test_config_require_returns_value(cfg) -> None:
    cfg.set("secret", "abc123")
    assert cfg.require("secret") == "abc123"


def test_config_require_raises_when_missing(cfg) -> None:
    with pytest.raises(ConfigError, match="Required configuration key"):
        cfg.require("nonexistent")


# ---------------------------------------------------------------------------
# Env-var overrides
# ---------------------------------------------------------------------------


def test_config_env_override(cfg, monkeypatch) -> None:
    cfg.set("server.port", 8000)
    monkeypatch.setenv("TESTAPP__SERVER__PORT", "9000")
    assert cfg.get("server.port") == "9000"


def test_config_env_override_with_type_hint_int(cfg, monkeypatch) -> None:
    monkeypatch.setenv("TESTAPP__WORKERS", "4")
    assert cfg.get("workers", type_hint=int) == 4


def test_config_env_override_with_type_hint_float(cfg, monkeypatch) -> None:
    monkeypatch.setenv("TESTAPP__THRESHOLD", "0.95")
    assert cfg.get("threshold", type_hint=float) == pytest.approx(0.95)


@pytest.mark.parametrize(
    "env_val,expected",
    [
        ("1", True),
        ("true", True),
        ("yes", True),
        ("on", True),
        ("0", False),
        ("false", False),
        ("no", False),
    ],
)
def test_config_env_bool_coercion(cfg, monkeypatch, env_val: str, expected: bool) -> None:
    monkeypatch.setenv("TESTAPP__FLAG", env_val)
    assert cfg.get("flag", type_hint=bool) is expected


def test_config_env_bad_int_raises(cfg, monkeypatch) -> None:
    monkeypatch.setenv("TESTAPP__PORT", "notanumber")
    with pytest.raises(ConfigError):
        cfg.get("port", type_hint=int)


def test_config_env_takes_precedence_over_set(cfg, monkeypatch) -> None:
    cfg.set("log.level", "info")
    monkeypatch.setenv("TESTAPP__LOG__LEVEL", "debug")
    assert cfg.get("log.level") == "debug"


def test_config_no_env_falls_back_to_set(cfg) -> None:
    cfg.set("log.level", "warning")
    assert cfg.get("log.level") == "warning"


# ---------------------------------------------------------------------------
# all / reset
# ---------------------------------------------------------------------------


def test_config_all_returns_snapshot(cfg) -> None:
    cfg.set("a", 1)
    cfg.set("b", 2)
    all_cfg = cfg.all()
    assert all_cfg["a"] == 1
    assert all_cfg["b"] == 2


def test_config_all_is_copy(cfg) -> None:
    cfg.set("x", 10)
    snapshot = cfg.all()
    snapshot["x"] = 999
    assert cfg.get("x") == 10


def test_config_reset_clears(cfg) -> None:
    cfg.set("x", 1)
    cfg.reset()
    assert cfg.get("x") is None


# ---------------------------------------------------------------------------
# Global config
# ---------------------------------------------------------------------------


def test_get_global_config_returns_same_instance() -> None:
    c1 = get_global_config()
    c2 = get_global_config()
    assert c1 is c2


# ---------------------------------------------------------------------------
# Parametrized
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key,value",
    [
        ("db.host", "localhost"),
        ("db.port", 5432),
        ("feature.enabled", True),
        ("threshold", 0.75),
    ],
)
def test_config_set_and_get(key: str, value: object) -> None:
    cfg = ConfigManager()
    cfg.set(key, value)
    assert cfg.get(key) == value


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_config_manager_all_returns_dict() -> None:
    from app.config_manager import ConfigManager

    cm = ConfigManager()
    cm.set("x", 1)
    result = cm.all()
    assert isinstance(result, dict)
    assert "x" in result


def test_config_manager_reset_clears_all() -> None:
    from app.config_manager import ConfigManager

    cm = ConfigManager()
    cm.set("key", "value")
    cm.reset()
    assert cm.get("key") is None


def test_config_manager_require_missing_raises() -> None:
    from app.config_manager import ConfigError, ConfigManager

    cm = ConfigManager()
    with pytest.raises(ConfigError):
        cm.require("definitely_missing_key")


def test_config_manager_require_present_returns_value() -> None:
    from app.config_manager import ConfigManager

    cm = ConfigManager()
    cm.set("present_key", "some_value")
    assert cm.require("present_key") == "some_value"


def test_get_global_config_singleton() -> None:
    from app.config_manager import get_global_config

    gc1 = get_global_config()
    gc2 = get_global_config()
    assert gc1 is gc2
