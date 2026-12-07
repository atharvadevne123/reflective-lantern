"""Tests for the has_key() helper in energy_seer cache module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import app.cache as cache_module
from app.cache import clear_all, has_key, set_cache


@pytest.fixture(autouse=True)
def reset_cache():
    cache_module._store.clear()
    yield
    cache_module._store.clear()


class TestHasKey:
    def test_missing_key_returns_false(self) -> None:
        assert has_key("nonexistent") is False

    def test_present_key_returns_true(self) -> None:
        set_cache("alpha", 42)
        assert has_key("alpha") is True

    def test_cleared_cache_returns_false(self) -> None:
        set_cache("beta", "value")
        clear_all()
        assert has_key("beta") is False

    def test_multiple_keys(self) -> None:
        set_cache("x", 1)
        set_cache("y", 2)
        assert has_key("x") is True
        assert has_key("y") is True
        assert has_key("z") is False
