"""Extended tests for social-pulse FeatureCache — LRU eviction, TTL expiry and stats."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from app.feature_store import FeatureCache


class TestFeatureCacheLRU:
    """Tests for LRU eviction behaviour."""

    def test_evicts_oldest_entry_when_full(self) -> None:
        """Cache should evict the least-recently-used key when over capacity."""
        cache = FeatureCache(max_size=3)
        cache.set("a", {"v": 1})
        cache.set("b", {"v": 2})
        cache.set("c", {"v": 3})
        cache.set("d", {"v": 4})
        assert cache.get("a") is None  # evicted

    def test_access_promotes_entry(self) -> None:
        """Reading a key should promote it so it is not the next eviction target."""
        cache = FeatureCache(max_size=3)
        cache.set("a", {"v": 1})
        cache.set("b", {"v": 2})
        cache.set("c", {"v": 3})
        cache.get("a")  # promote "a"
        cache.set("d", {"v": 4})  # "b" should be evicted instead
        assert cache.get("a") is not None
        assert cache.get("b") is None

    def test_overwrite_keeps_capacity(self) -> None:
        """Overwriting an existing key should not increase the entry count."""
        cache = FeatureCache(max_size=2)
        cache.set("x", {"v": 1})
        cache.set("x", {"v": 99})
        assert len(cache._store) == 1

    def test_capacity_respected(self) -> None:
        """Cache should never hold more entries than max_size."""
        cache = FeatureCache(max_size=5)
        for i in range(20):
            cache.set(str(i), {"v": i})
        assert len(cache._store) <= 5


class TestFeatureCacheTTL:
    """Tests for TTL expiry behaviour."""

    def test_expired_entry_returns_none(self) -> None:
        """An entry accessed after its TTL should return None."""
        cache = FeatureCache(max_size=10, ttl_seconds=0.01)
        cache.set("key", {"v": 42})
        time.sleep(0.05)
        assert cache.get("key") is None

    def test_valid_entry_returned_within_ttl(self) -> None:
        """An entry accessed before its TTL elapses should be returned."""
        cache = FeatureCache(max_size=10, ttl_seconds=60.0)
        cache.set("key", {"v": 42})
        assert cache.get("key") == {"v": 42}

    def test_expired_entry_removed_from_store(self) -> None:
        """Accessing an expired key should remove it from the internal store."""
        cache = FeatureCache(max_size=10, ttl_seconds=0.01)
        cache.set("key", {"v": 1})
        time.sleep(0.05)
        cache.get("key")
        assert "key" not in cache._store


class TestFeatureCacheStats:
    """Tests for hit/miss counters."""

    def test_hit_increments_counter(self) -> None:
        """cache._hits should increment on each cache hit."""
        cache = FeatureCache(max_size=10)
        cache.set("k", {"v": 1})
        cache.get("k")
        assert cache._hits == 1

    def test_miss_increments_counter(self) -> None:
        """cache._misses should increment on each cache miss."""
        cache = FeatureCache(max_size=10)
        cache.get("missing")
        assert cache._misses == 1

    def test_hit_rate_calculation(self) -> None:
        """hit_rate property or manual calc should reflect actual traffic."""
        cache = FeatureCache(max_size=10)
        cache.set("k", {"v": 1})
        cache.get("k")  # hit
        cache.get("k")  # hit
        cache.get("x")  # miss
        total = cache._hits + cache._misses
        assert total == 3
        assert cache._hits == 2


class TestFeatureCacheInvalidation:
    """Tests for key invalidation and clearing."""

    def test_invalidate_removes_key(self) -> None:
        """invalidate() should remove the key from the store."""
        cache = FeatureCache(max_size=10)
        cache.set("key", {"v": 1})
        cache.invalidate("key")
        assert cache.get("key") is None

    def test_invalidate_missing_key_returns_false(self) -> None:
        """invalidate() should return False for a key that does not exist."""
        cache = FeatureCache(max_size=10)
        result = cache.invalidate("nonexistent")
        assert result is False

    def test_get_all_keys_returns_current_keys(self) -> None:
        """get_all_keys() should return the set of current cache keys."""
        cache = FeatureCache(max_size=10)
        cache.set("a", {"v": 1})
        cache.set("b", {"v": 2})
        keys = cache.get_all_keys()
        assert set(keys) >= {"a", "b"}
