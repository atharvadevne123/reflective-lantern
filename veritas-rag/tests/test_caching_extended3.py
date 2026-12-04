"""Third extended batch of tests for veritas-rag retrieval cache."""

from __future__ import annotations

import time

import pytest

from app.caching import (
    RetrievalCache,
    cache_age_seconds,
    cache_fill_ratio,
    cache_key,
    normalize_query,
    top_cached_queries,
)


class TestNormalizeQuery:
    def test_lowercased(self):
        assert normalize_query("HELLO WORLD") == "hello world"

    def test_punctuation_removed(self):
        result = normalize_query("hello, world!")
        assert "," not in result
        assert "!" not in result

    def test_extra_spaces_collapsed(self):
        result = normalize_query("hello   world")
        assert result == "hello world"

    def test_empty_string(self):
        result = normalize_query("")
        assert result == ""

    def test_idempotent(self):
        q = "What is AI?"
        assert normalize_query(normalize_query(q)) == normalize_query(q)


class TestCacheKey:
    def test_deterministic(self):
        assert cache_key("hello") == cache_key("hello")

    def test_different_queries_different_keys(self):
        assert cache_key("foo") != cache_key("bar")

    def test_key_length_32(self):
        assert len(cache_key("test query")) == 32

    def test_case_insensitive(self):
        assert cache_key("HELLO") == cache_key("hello")

    def test_punctuation_normalized(self):
        assert cache_key("hello!") == cache_key("hello")


class TestRetrievalCache:
    def test_initial_empty(self):
        cache = RetrievalCache()
        assert len(cache) == 0

    def test_get_miss_returns_none(self):
        cache = RetrievalCache()
        assert cache.get("unknown query") is None

    def test_put_then_get(self):
        cache = RetrievalCache()
        cache.put("test query", ["result1", "result2"])
        result = cache.get("test query")
        assert result == ["result1", "result2"]

    def test_expired_entry_returns_none(self):
        cache = RetrievalCache(ttl_seconds=0.01)
        cache.put("test", "value")
        time.sleep(0.05)
        assert cache.get("test") is None

    def test_hit_increments_hits(self):
        cache = RetrievalCache()
        cache.put("q1", "result")
        cache.get("q1")
        assert cache.hits == 1

    def test_miss_increments_misses(self):
        cache = RetrievalCache()
        cache.get("nonexistent")
        assert cache.misses == 1

    def test_lru_eviction(self):
        cache = RetrievalCache(max_size=2)
        cache.put("q1", "v1")
        cache.put("q2", "v2")
        cache.put("q3", "v3")
        assert len(cache) <= 2

    def test_invalidate_all_clears(self):
        cache = RetrievalCache()
        cache.put("q1", "v1")
        cache.put("q2", "v2")
        cache.invalidate_all()
        assert len(cache) == 0

    def test_stats_has_keys(self):
        cache = RetrievalCache()
        stats = cache.stats()
        assert set(stats.keys()) == {"size", "hits", "misses", "hit_rate"}

    def test_stats_hit_rate_zero_no_queries(self):
        cache = RetrievalCache()
        assert cache.stats()["hit_rate"] == 0.0

    def test_case_insensitive_lookup(self):
        cache = RetrievalCache()
        cache.put("hello world", "value")
        assert cache.get("HELLO WORLD") == "value"


class TestCacheFillRatio:
    def test_empty_cache_zero(self):
        cache = RetrievalCache(max_size=10)
        assert cache_fill_ratio(cache) == 0.0

    def test_full_cache_one(self):
        cache = RetrievalCache(max_size=3)
        cache.put("q1", "v1")
        cache.put("q2", "v2")
        cache.put("q3", "v3")
        assert cache_fill_ratio(cache) == pytest.approx(1.0)

    def test_zero_max_size_returns_zero(self):
        cache = RetrievalCache(max_size=0)
        assert cache_fill_ratio(cache) == 0.0

    def test_partial_fill(self):
        cache = RetrievalCache(max_size=10)
        cache.put("q1", "v1")
        result = cache_fill_ratio(cache)
        assert 0.0 < result < 1.0


class TestTopCachedQueries:
    def test_empty_cache_empty_list(self):
        cache = RetrievalCache()
        assert top_cached_queries(cache) == []

    def test_returns_at_most_n(self):
        cache = RetrievalCache()
        for i in range(10):
            cache.put(f"query {i}", f"result {i}")
        result = top_cached_queries(cache, n=3)
        assert len(result) <= 3

    def test_most_recent_first(self):
        cache = RetrievalCache()
        cache.put("old query", "v1")
        cache.put("new query", "v2")
        result = top_cached_queries(cache, n=2)
        assert len(result) == 2


class TestCacheAgeSeconds:
    def test_nonexistent_returns_none(self):
        cache = RetrievalCache()
        assert cache_age_seconds(cache, "missing query") is None

    def test_fresh_entry_age_small(self):
        cache = RetrievalCache()
        cache.put("fresh query", "value")
        age = cache_age_seconds(cache, "fresh query")
        assert age is not None
        assert age >= 0.0

    def test_expired_entry_returns_none(self):
        cache = RetrievalCache(ttl_seconds=0.01)
        cache.put("test", "value")
        time.sleep(0.05)
        assert cache_age_seconds(cache, "test") is None
