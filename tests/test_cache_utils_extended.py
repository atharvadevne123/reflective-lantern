"""Extended tests for app/cache_utils.py – TTLCache get/set/evict, invalidate_prefix, get_or_set."""

from __future__ import annotations

import time

import pytest

from app.cache_utils import TTLCache, get_or_set, invalidate_prefix


class TestTTLCacheBasics:
    def test_set_and_get(self) -> None:
        cache = TTLCache(ttl=60.0)
        cache.set("key", 42)
        assert cache.get("key") == 42

    def test_missing_key_returns_default(self) -> None:
        cache = TTLCache(ttl=60.0)
        assert cache.get("missing", default="fallback") == "fallback"

    def test_missing_key_returns_none_by_default(self) -> None:
        cache = TTLCache(ttl=60.0)
        assert cache.get("missing") is None

    def test_overwrite_key(self) -> None:
        cache = TTLCache(ttl=60.0)
        cache.set("x", 1)
        cache.set("x", 2)
        assert cache.get("x") == 2

    def test_zero_ttl_raises(self) -> None:
        with pytest.raises(ValueError):
            TTLCache(ttl=0.0)

    def test_negative_ttl_raises(self) -> None:
        with pytest.raises(ValueError):
            TTLCache(ttl=-1.0)

    def test_negative_max_size_raises(self) -> None:
        with pytest.raises(ValueError):
            TTLCache(ttl=60.0, max_size=-1)


class TestTTLCacheExpiry:
    def test_expired_entry_returns_default(self) -> None:
        cache = TTLCache(ttl=0.01)
        cache.set("x", 99)
        time.sleep(0.05)
        assert cache.get("x") is None

    def test_non_expired_entry_accessible(self) -> None:
        cache = TTLCache(ttl=10.0)
        cache.set("x", 99)
        assert cache.get("x") == 99


class TestTTLCacheMaxSize:
    def test_max_size_evicts_oldest(self) -> None:
        cache = TTLCache(ttl=60.0, max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)  # should evict "a"
        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") == 3


class TestInvalidatePrefix:
    def test_invalidates_matching_keys(self) -> None:
        cache = TTLCache(ttl=60.0)
        cache.set("user:1", "alice")
        cache.set("user:2", "bob")
        cache.set("session:1", "data")
        count = invalidate_prefix(cache, "user:")
        assert count == 2
        assert cache.get("user:1") is None
        assert cache.get("user:2") is None
        assert cache.get("session:1") == "data"

    def test_no_matching_keys_returns_zero(self) -> None:
        cache = TTLCache(ttl=60.0)
        cache.set("other:key", "value")
        count = invalidate_prefix(cache, "missing:")
        assert count == 0


class TestGetOrSet:
    def test_calls_factory_on_miss(self) -> None:
        cache = TTLCache(ttl=60.0)
        calls: list[int] = []

        def factory():
            calls.append(1)
            return 42

        result = get_or_set(cache, "k", factory)
        assert result == 42
        assert len(calls) == 1

    def test_uses_cached_value_on_hit(self) -> None:
        cache = TTLCache(ttl=60.0)
        calls: list[int] = []

        def factory():
            calls.append(1)
            return 42

        get_or_set(cache, "k", factory)
        get_or_set(cache, "k", factory)
        assert len(calls) == 1

    def test_different_keys_call_factory_separately(self) -> None:
        cache = TTLCache(ttl=60.0)
        v1 = get_or_set(cache, "k1", lambda: 1)
        v2 = get_or_set(cache, "k2", lambda: 2)
        assert v1 == 1
        assert v2 == 2
