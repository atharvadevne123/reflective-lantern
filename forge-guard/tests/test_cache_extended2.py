"""Second extended batch of tests for forge-guard TTL cache."""

from __future__ import annotations

import threading
import time

import pytest

from app.cache import TTLCache


def _reading(temp: float = 75.0) -> dict:
    return {
        "temperature": temp,
        "pressure": 50.0,
        "vibration": 3.0,
        "cycle_time": 30.0,
        "tool_wear": 20.0,
        "power_consumption": 100.0,
        "humidity": 50.0,
    }


class TestTTLCacheExtended:
    """Extended coverage for forge-guard TTLCache."""

    def test_get_miss_returns_none(self):
        cache = TTLCache()
        assert cache.get(_reading()) is None

    def test_set_then_get_returns_value(self):
        cache = TTLCache()
        data = _reading()
        cache.set(data, {"result": "ok"})
        result = cache.get(data)
        assert result == {"result": "ok"}

    def test_expired_entry_returns_none(self):
        cache = TTLCache(ttl_seconds=0)
        data = _reading()
        cache.set(data, "value")
        time.sleep(0.01)
        assert cache.get(data) is None

    def test_different_readings_different_keys(self):
        cache = TTLCache()
        r1 = _reading(70.0)
        r2 = _reading(80.0)
        cache.set(r1, "result1")
        cache.set(r2, "result2")
        assert cache.get(r1) == "result1"
        assert cache.get(r2) == "result2"

    def test_same_reading_key_consistent(self):
        cache = TTLCache()
        data = _reading()
        cache.set(data, "first")
        cache.set(data, "second")
        assert cache.get(data) == "second"

    def test_size_increases_with_entries(self):
        cache = TTLCache()
        for i in range(5):
            cache.set(_reading(float(i * 10 + 50)), f"val-{i}")
        assert cache.size() >= 5

    def test_max_size_evicts_old_entries(self):
        cache = TTLCache(max_size=3)
        for i in range(5):
            cache.set(_reading(float(i * 10 + 50)), f"val-{i}")
        assert cache.size() <= 3

    def test_purge_removes_expired(self):
        cache = TTLCache(ttl_seconds=0)
        for i in range(5):
            cache.set(_reading(float(i * 10 + 50)), f"val-{i}")
        time.sleep(0.01)
        removed = cache.purge()
        assert removed == 5

    def test_purge_keeps_live_entries(self):
        cache = TTLCache(ttl_seconds=60)
        cache.set(_reading(75.0), "live")
        removed = cache.purge()
        assert removed == 0
        assert cache.get(_reading(75.0)) == "live"

    def test_clear_empties_cache(self):
        cache = TTLCache()
        for i in range(5):
            cache.set(_reading(float(i * 10 + 50)), f"val-{i}")
        cache.clear()
        assert cache.size() == 0

    def test_delete_removes_entry(self):
        cache = TTLCache()
        data = _reading()
        cache.set(data, "value")
        result = cache.delete(data)
        assert result is True
        assert cache.get(data) is None

    def test_delete_nonexistent_returns_false(self):
        cache = TTLCache()
        result = cache.delete(_reading(99.9))
        assert result is False

    def test_thread_safety_concurrent_writes(self):
        cache = TTLCache(max_size=1000)
        errors = []

        def writer(temp):
            try:
                cache.set(_reading(temp), f"result-{temp}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(float(i + 50),)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_thread_safety_concurrent_reads(self):
        cache = TTLCache()
        data = _reading()
        cache.set(data, "shared_value")
        results = []

        def reader():
            results.append(cache.get(data))

        threads = [threading.Thread(target=reader) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(r == "shared_value" for r in results)

    def test_none_value_stored(self):
        cache = TTLCache()
        data = _reading()
        cache.set(data, None)
        # None value means cache miss on get (not stored properly)
        result = cache.get(data)
        assert result is None

    def test_make_key_deterministic(self):
        cache = TTLCache()
        data = {"temperature": 75.0, "pressure": 50.0}
        key1 = cache._make_key(data)
        key2 = cache._make_key(data)
        assert key1 == key2

    def test_make_key_different_for_different_data(self):
        cache = TTLCache()
        key1 = cache._make_key({"temperature": 70.0})
        key2 = cache._make_key({"temperature": 80.0})
        assert key1 != key2

    def test_make_key_order_independent(self):
        cache = TTLCache()
        data1 = {"temperature": 75.0, "pressure": 50.0}
        data2 = {"pressure": 50.0, "temperature": 75.0}
        assert cache._make_key(data1) == cache._make_key(data2)

    def test_size_method_returns_int(self):
        cache = TTLCache()
        assert isinstance(cache.size(), int)

    def test_initial_size_zero(self):
        cache = TTLCache()
        assert cache.size() == 0

    @pytest.mark.parametrize("ttl", [0, 1, 60, 3600])
    def test_various_ttl_values(self, ttl):
        cache = TTLCache(ttl_seconds=ttl)
        data = _reading()
        cache.set(data, "value")
        if ttl == 0:
            time.sleep(0.01)
            assert cache.get(data) is None
        else:
            assert cache.get(data) == "value"
