"""Extended tests for FeatureCache in feature_store.py."""

from __future__ import annotations

import time

from app.feature_store import FeatureCache


def test_set_and_get() -> None:
    cache = FeatureCache()
    cache.set("k1", {"a": 1})
    assert cache.get("k1") == {"a": 1}


def test_get_missing_returns_none() -> None:
    cache = FeatureCache()
    assert cache.get("missing") is None


def test_hit_rate_after_hits_and_misses() -> None:
    cache = FeatureCache()
    cache.set("x", {})
    cache.get("x")
    cache.get("y")
    assert cache.hit_rate == 0.5


def test_size_increases_on_set() -> None:
    cache = FeatureCache(max_size=10)
    cache.set("a", {})
    cache.set("b", {})
    assert cache.size == 2


def test_max_size_evicts_oldest() -> None:
    cache = FeatureCache(max_size=2)
    cache.set("a", {})
    cache.set("b", {})
    cache.set("c", {})
    assert cache.size == 2
    assert cache.get("a") is None


def test_invalidate_removes_key() -> None:
    cache = FeatureCache()
    cache.set("k", {"v": 1})
    assert cache.invalidate("k") is True
    assert cache.get("k") is None


def test_invalidate_missing_returns_false() -> None:
    cache = FeatureCache()
    assert cache.invalidate("ghost") is False


def test_clear_empties_cache() -> None:
    cache = FeatureCache()
    cache.set("a", {})
    cache.set("b", {})
    cache.clear()
    assert cache.size == 0
    assert cache.hit_rate == 0.0


def test_stats_has_expected_keys() -> None:
    cache = FeatureCache()
    cache.set("x", {})
    s = cache.stats()
    assert {"size", "max_size", "hits", "misses", "hit_rate"}.issubset(s)


def test_get_all_keys_order() -> None:
    cache = FeatureCache()
    cache.set("first", {})
    cache.set("second", {})
    keys = cache.get_all_keys()
    assert keys == ["first", "second"]


def test_warm_inserts_entries() -> None:
    cache = FeatureCache(max_size=5)
    n = cache.warm({"a": {"f": 1}, "b": {"f": 2}})
    assert n == 2
    assert cache.size == 2


def test_evict_expired_removes_stale() -> None:
    cache = FeatureCache(ttl_seconds=0.01)
    cache.set("old", {"v": 1})
    time.sleep(0.05)
    removed = cache.evict_expired()
    assert removed >= 1
    assert cache.get("old") is None


def test_evict_expired_keeps_fresh() -> None:
    cache = FeatureCache(ttl_seconds=60.0)
    cache.set("fresh", {"v": 1})
    removed = cache.evict_expired()
    assert removed == 0
    assert cache.get("fresh") is not None
