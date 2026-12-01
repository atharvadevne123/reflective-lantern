"""Hierarchical configuration manager with environment-variable overrides.

Supports layered config (defaults → file → env), dot-notation access,
typed coercion, and simple validation for application settings.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ConfigManager",
    "ConfigError",
    "get_global_config",
]

_GLOBAL_CONFIG: ConfigManager | None = None


class ConfigError(Exception):
    """Raised when a configuration value is missing or invalid."""


def _coerce(value: str, type_hint: type) -> Any:
    """Coerce a string value to the given Python type."""
    if type_hint is bool:
        return value.lower() in ("1", "true", "yes", "on")
    if type_hint is int:
        return int(value)
    if type_hint is float:
        return float(value)
    return value


class ConfigManager:
    """Layered configuration store with env-var overrides.

    Layers (highest to lowest priority):
    1. Environment variables (prefix + uppercased key with ``__`` as separator)
    2. Explicitly ``set()`` overrides
    3. Loaded defaults
    """

    def __init__(self, env_prefix: str = "APP") -> None:
        """Initialise the config manager with the given environment variable prefix."""
        self._env_prefix = env_prefix.upper().rstrip("_")
        self._data: dict[str, Any] = {}

    def load(self, defaults: dict[str, Any]) -> None:
        """Merge *defaults* into the config (does not overwrite existing keys)."""
        for key, value in defaults.items():
            if key not in self._data:
                self._data[key] = value

    def set(self, key: str, value: Any) -> None:
        """Explicitly set a configuration key (overrides defaults)."""
        self._data[key] = value

    def _env_key(self, key: str) -> str:
        """Convert dot-notation key to environment variable name."""
        return f"{self._env_prefix}__{key.upper().replace('.', '__')}"

    def get(self, key: str, default: Any = None, type_hint: type | None = None) -> Any:
        """Return the value for *key* with env-var override applied.

        Args:
            key: Dot-notation configuration key.
            default: Fallback when key is not found.
            type_hint: Coerce env-var string to this Python type.

        Returns:
            The resolved configuration value.
        """
        env_key = self._env_key(key)
        env_val = os.environ.get(env_key)
        if env_val is not None:
            if type_hint is not None:
                try:
                    return _coerce(env_val, type_hint)
                except (ValueError, TypeError) as exc:
                    raise ConfigError(
                        f"Cannot coerce env {env_key}={env_val!r} to {type_hint.__name__}"
                    ) from exc
            return env_val
        return self._data.get(key, default)

    def require(self, key: str, type_hint: type | None = None) -> Any:
        """Return the value for *key*, raising :class:`ConfigError` if absent.

        Args:
            key: Dot-notation configuration key.
            type_hint: Optional type coercion for env-var values.

        Raises:
            ConfigError: If the key is not found in any layer.
        """
        value = self.get(key, default=_SENTINEL, type_hint=type_hint)
        if value is _SENTINEL:
            raise ConfigError(f"Required configuration key {key!r} is not set")
        return value

    def all(self) -> dict[str, Any]:
        """Return a snapshot of all in-memory configuration values."""
        return dict(self._data)

    def reset(self) -> None:
        """Clear all configuration values."""
        self._data.clear()


_SENTINEL = object()


def get_global_config() -> ConfigManager:
    """Return (and lazily create) the module-level global :class:`ConfigManager`."""
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG is None:
        _GLOBAL_CONFIG = ConfigManager()
    return _GLOBAL_CONFIG
