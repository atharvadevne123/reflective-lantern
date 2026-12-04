"""Extended tests for Property-Sage PredictionCache."""

from __future__ import annotations

import time

import pytest

from app.cache import PredictionCache


class TestMakeKey:
    def test_deterministic(self):
        payload = {"bedrooms": 3, "sqft": 1500}
        assert PredictionCache.make_key(payload) == PredictionCache.make_key(payload)

    def test_different_payloads_different_keys(self):
        k1 = PredictionCache.make_key({"a": 1})
        k2 = PredictionCache.make_key({"a": 2})
        assert k1 != k2

    def test_key_length_16(self):
        key = PredictionCache.make_key({"x": 1})
        assert len(key) == 16

    def test_key_is_string(self):
        key = PredictionCache.make_key({"x": 1})
        assert isinstance(key, str)

    def test_empty_dict(self):
        key = PredictionCache.make_key({})
        assert isinstance(key, str)
        assert len(key) == 16


class TestGetSet:
    def test_set_then_get(self):
        cache = PredictionCache()
        cache.set("k1", 42)
        assert cache.get("k1") == 42

    def test_get_missing_returns_none(self):
        cache = PredictionCache()
        assert cache.get("nonexistent") is None

    def test_overwrite_key(self):
        cache = PredictionCache()
        cache.set("k", "first")
        cache.set("k", "second")
        assert cache.get("k") == "second"

    def test_stores_dict_value(self):
        cache = PredictionCache()
        val = {"price": 500000.0}
        cache.set("key", val)
        assert cache.get("key") == val

    def test_stores_list_value(self):
        cache = PredictionCache()
        cache.set("key", [1, 2, 3])
        assert cache.get("key") == [1, 2, 3]

    def test_ttl_expiry(self):
        cache = PredictionCache(ttl_seconds=1)
        cache.set("k", "value")
        assert cache.get("k") == "value"
        time.sleep(1.1)
        assert cache.get("k") is None

    def test_valid_before_expiry(self):
        cache = PredictionCache(ttl_seconds=10)
        cache.set("k", "value")
        assert cache.get("k") == "value"


class TestSize:
    def test_empty_cache_size_zero(self):
        cache = PredictionCache()
        assert cache.size() == 0

    def test_size_increases(self):
        cache = PredictionCache()
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.size() == 2

    def test_overwrite_does_not_increase_size(self):
        cache = PredictionCache()
        cache.set("k", 1)
        cache.set("k", 2)
        assert cache.size() == 1

    def test_size_after_clear(self):
        cache = PredictionCache()
        cache.set("a", 1)
        cache.clear()
        assert cache.size() == 0


class TestInvalidate:
    def test_invalidate_removes_key(self):
        cache = PredictionCache()
        cache.set("k", "v")
        cache.invalidate("k")
        assert cache.get("k") is None

    def test_invalidate_missing_no_error(self):
        cache = PredictionCache()
        cache.invalidate("nonexistent")

    def test_invalidate_reduces_size(self):
        cache = PredictionCache()
        cache.set("k", "v")
        cache.invalidate("k")
        assert cache.size() == 0


class TestClear:
    def test_clear_empties_cache(self):
        cache = PredictionCache()
        for i in range(5):
            cache.set(str(i), i)
        cache.clear()
        assert cache.size() == 0

    def test_clear_makes_all_misses(self):
        cache = PredictionCache()
        cache.set("k", "v")
        cache.clear()
        assert cache.get("k") is None


class TestLRUEviction:
    def test_lru_eviction_at_max_size(self):
        cache = PredictionCache(max_size=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)
        assert cache.size() == 3
        assert cache.get("d") == 4

    @pytest.mark.parametrize("max_size", [1, 2, 5])
    def test_size_never_exceeds_max(self, max_size):
        cache = PredictionCache(max_size=max_size)
        for i in range(max_size + 10):
            cache.set(str(i), i)
        assert cache.size() <= max_size
