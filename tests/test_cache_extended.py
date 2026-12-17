"""Extended tests for app.cache – TTLCache helpers and edge cases."""

from __future__ import annotations

import pytest

from app.cache import (
    TTLCache,
    batch_delete,
    batch_get,
    batch_set,
    build_cache_key,
    cache_fill_rate,
    cache_hit_rate,
    cache_miss_rate,
    cache_remaining_capacity,
    get_or_default,
    is_cache_empty,
    peek,
    warm_cache,
)


class TestTTLCacheBasics:
    def test_set_and_get(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        c.set("k", "v")
        assert c.get("k") == "v"

    def test_missing_key_returns_none(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        assert c.get("nope") is None

    def test_overwrite_key(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        c.set("k", "v1")
        c.set("k", "v2")
        assert c.get("k") == "v2"

    def test_capacity_eviction(self) -> None:
        c = TTLCache(ttl=100, max_size=3)
        for i in range(5):
            c.set(f"k{i}", i)
        assert len(c) <= 3


class TestCacheHelpers:
    def test_build_cache_key_joins_parts(self) -> None:
        key = build_cache_key("model", "v1", "predict")
        assert "model" in key
        assert "v1" in key

    def test_warm_cache_returns_count(self) -> None:
        c = TTLCache(ttl=10, max_size=100)
        n = warm_cache(c, {"a": 1, "b": 2, "c": 3})
        assert n == 3

    def test_batch_set_and_get(self) -> None:
        c = TTLCache(ttl=10, max_size=100)
        batch_set(c, {"x": 10, "y": 20})
        result = batch_get(c, ["x", "y", "z"])
        assert result["x"] == 10
        assert result["y"] == 20
        assert result.get("z") is None

    def test_batch_delete_returns_count(self) -> None:
        c = TTLCache(ttl=10, max_size=100)
        batch_set(c, {"a": 1, "b": 2})
        deleted = batch_delete(c, ["a", "b", "missing"])
        assert deleted == 2

    def test_peek_no_side_effect_on_hits(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        c.set("k", "v")
        peek(c, "k")
        peek(c, "k")
        assert c.hits == 0

    def test_get_or_default_missing(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        assert get_or_default(c, "nope", "fallback") == "fallback"

    def test_is_cache_empty_true_for_new(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        assert is_cache_empty(c) is True

    def test_is_cache_empty_false_after_set(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        c.set("k", "v")
        assert is_cache_empty(c) is False


class TestCacheRates:
    @pytest.mark.parametrize(
        "hits,misses,expected_hit_rate",
        [(10, 0, 1.0), (0, 10, 0.0), (5, 5, 0.5)],
    )
    def test_hit_rate(self, hits: int, misses: int, expected_hit_rate: float) -> None:
        assert cache_hit_rate(hits, misses) == pytest.approx(expected_hit_rate)

    def test_hit_and_miss_rates_sum_to_one(self) -> None:
        assert cache_hit_rate(3, 7) + cache_miss_rate(3, 7) == pytest.approx(1.0)

    def test_fill_rate_zero_for_empty(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        assert cache_fill_rate(c) == pytest.approx(0.0)

    def test_remaining_capacity_decreases(self) -> None:
        c = TTLCache(ttl=10, max_size=10)
        cap_before = cache_remaining_capacity(c)
        c.set("k", "v")
        assert cache_remaining_capacity(c) < cap_before
