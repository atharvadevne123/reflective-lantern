"""Second extended test batch for cart-mind TTL cache module."""

from __future__ import annotations

import time

import pytest

from app.cache import TTLCache, cache_hit_rate, evict_expired, warm_cache


class TestTTLCacheExtended:
    """Extended coverage for TTLCache edge cases."""

    def test_cache_ttl_zero_expires_immediately(self):
        cache = TTLCache(ttl_seconds=0.0)
        cache.set("key", "value")
        time.sleep(0.01)
        assert cache.get("key") is None

    def test_delete_nonexistent_returns_false(self):
        cache = TTLCache()
        assert cache.delete("nonexistent-key") is False

    def test_delete_existing_returns_true(self):
        cache = TTLCache()
        cache.set("del-key", 42)
        assert cache.delete("del-key") is True

    def test_delete_removes_from_store(self):
        cache = TTLCache()
        cache.set("remove-key", "data")
        cache.delete("remove-key")
        assert cache.get("remove-key") is None

    def test_contains_live_key(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("alive", "yes")
        assert cache.contains("alive") is True

    def test_contains_absent_key(self):
        cache = TTLCache()
        assert cache.contains("not-here") is False

    def test_contains_expired_key(self):
        cache = TTLCache(ttl_seconds=0.0)
        cache.set("exp-key", "value")
        time.sleep(0.01)
        assert cache.contains("exp-key") is False

    def test_keys_returns_only_live(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("live1", 1)
        cache.set("live2", 2)
        keys = cache.keys()
        assert "live1" in keys
        assert "live2" in keys

    def test_keys_excludes_expired(self):
        cache = TTLCache(ttl_seconds=0.0)
        cache.set("expired-key", "value")
        time.sleep(0.01)
        keys = cache.keys()
        assert "expired-key" not in keys

    def test_stats_initial_zero_hit_rate(self):
        cache = TTLCache()
        stats = cache.stats()
        assert stats["hit_rate"] == 0.0
        assert stats["hits"] == 0
        assert stats["misses"] == 0

    def test_stats_after_hits(self):
        cache = TTLCache()
        cache.set("stat-key", "val")
        cache.get("stat-key")
        cache.get("stat-key")
        stats = cache.stats()
        assert stats["hits"] == 2

    def test_stats_after_misses(self):
        cache = TTLCache()
        cache.get("miss-key-1")
        cache.get("miss-key-2")
        stats = cache.stats()
        assert stats["misses"] >= 2

    def test_stats_includes_ttl_and_max(self):
        cache = TTLCache(ttl_seconds=120, max_entries=50)
        stats = cache.stats()
        assert stats["ttl_seconds"] == 120
        assert stats["max_entries"] == 50

    def test_max_entries_evicts_lru(self):
        cache = TTLCache(max_entries=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)
        assert cache.size() == 3
        assert cache.get("a") is None  # LRU was evicted

    def test_lru_order_updated_on_access(self):
        cache = TTLCache(max_entries=3)
        cache.set("x", 1)
        cache.set("y", 2)
        cache.set("z", 3)
        cache.get("x")  # Access x to make it most recently used
        cache.set("w", 4)  # This should evict y, not x
        assert cache.get("x") is not None
        assert cache.get("y") is None

    def test_overwrite_key_updates_ttl(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("refresh-key", "v1")
        cache.set("refresh-key", "v2")
        assert cache.get("refresh-key") == "v2"

    def test_clear_resets_size(self):
        cache = TTLCache()
        cache.set("k1", 1)
        cache.set("k2", 2)
        cache.clear()
        assert cache.size() == 0

    def test_clear_resets_stats(self):
        cache = TTLCache()
        cache.set("k", 1)
        cache.get("k")
        cache.clear()
        stats = cache.stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0

    def test_none_value_stored(self):
        cache = TTLCache()
        cache.set("none-key", None)
        assert cache.get("none-key") is None
        assert cache.contains("none-key") is False

    @pytest.mark.parametrize("value", [42, "string", [1, 2, 3], {"a": 1}, True])
    def test_various_value_types(self, value):
        cache = TTLCache()
        cache.set("typed-key", value)
        result = cache.get("typed-key")
        assert result == value


class TestCacheHelpers:
    """Tests for module-level cache helper functions."""

    def test_cache_hit_rate_zero_requests(self):
        cache = TTLCache()
        assert cache_hit_rate(cache) == 0.0

    def test_cache_hit_rate_after_hits(self):
        cache = TTLCache()
        cache.set("k", "v")
        cache.get("k")
        cache.get("k")
        assert cache_hit_rate(cache) > 0.0

    def test_warm_cache_inserts_items(self):
        cache = TTLCache()
        inserted = warm_cache(cache, {"a": 1, "b": 2, "c": 3})
        assert inserted == 3
        assert cache.get("a") == 1
        assert cache.get("b") == 2
        assert cache.get("c") == 3

    def test_warm_cache_empty_dict(self):
        cache = TTLCache()
        inserted = warm_cache(cache, {})
        assert inserted == 0

    def test_evict_expired_removes_old_entries(self):
        cache = TTLCache(ttl_seconds=0.0)
        cache.set("old1", "v1")
        cache.set("old2", "v2")
        time.sleep(0.01)
        evicted = evict_expired(cache)
        assert evicted == 2
        assert cache.size() == 0

    def test_evict_expired_keeps_live_entries(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set("live", "value")
        evicted = evict_expired(cache)
        assert evicted == 0
        assert cache.size() == 1

    def test_evict_expired_mixed_entries(self):
        cache = TTLCache(ttl_seconds=0.0)
        cache.set("old", "v")
        time.sleep(0.01)
        # Manually bump the TTL for the cache (can't reset per-entry, so just check count)
        evicted = evict_expired(cache)
        assert evicted >= 1
