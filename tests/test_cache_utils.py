"""Tests for app.cache_utils module."""

from __future__ import annotations

import time

import pytest

from app.cache_utils import TTLCache, memoize_ttl


class TestTTLCacheSet:
    def test_set_and_get_returns_value(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("k", "v")
        assert cache.get("k") == "v"

    def test_missing_key_returns_default(self) -> None:
        cache = TTLCache(ttl=60)
        assert cache.get("missing") is None

    def test_missing_key_returns_custom_default(self) -> None:
        cache = TTLCache(ttl=60)
        assert cache.get("missing", "fallback") == "fallback"

    def test_overwrite_updates_value(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("k", 1)
        cache.set("k", 2)
        assert cache.get("k") == 2

    def test_invalid_ttl_raises(self) -> None:
        with pytest.raises(ValueError, match="ttl"):
            TTLCache(ttl=0)

    def test_negative_max_size_raises(self) -> None:
        with pytest.raises(ValueError, match="max_size"):
            TTLCache(ttl=60, max_size=-1)


class TestTTLCacheExpiry:
    def test_expired_entry_returns_default(self) -> None:
        cache = TTLCache(ttl=0.01)
        cache.set("k", "v")
        time.sleep(0.05)
        assert cache.get("k") is None

    def test_live_entry_not_expired(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("k", "alive")
        assert cache.get("k") == "alive"

    def test_evict_expired_removes_stale(self) -> None:
        cache = TTLCache(ttl=0.01)
        cache.set("a", 1)
        cache.set("b", 2)
        time.sleep(0.05)
        removed = cache.evict_expired()
        assert removed == 2
        assert len(cache) == 0


class TestTTLCacheContainsAndLen:
    def test_contains_true_for_live_key(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("x", 10)
        assert "x" in cache

    def test_contains_false_for_missing_key(self) -> None:
        cache = TTLCache(ttl=60)
        assert "missing" not in cache

    def test_len_reflects_stored_count(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("a", 1)
        cache.set("b", 2)
        assert len(cache) == 2

    def test_delete_reduces_len(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("a", 1)
        cache.delete("a")
        assert len(cache) == 0

    def test_delete_nonexistent_returns_false(self) -> None:
        cache = TTLCache(ttl=60)
        assert cache.delete("ghost") is False


class TestTTLCacheMaxSize:
    def test_max_size_evicts_oldest(self) -> None:
        cache = TTLCache(ttl=60, max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        assert len(cache) == 2

    def test_max_size_zero_unlimited(self) -> None:
        cache = TTLCache(ttl=60, max_size=0)
        for i in range(100):
            cache.set(str(i), i)
        assert len(cache) == 100


class TestTTLCacheKeys:
    def test_keys_returns_non_expired(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("x", 1)
        cache.set("y", 2)
        assert "x" in cache
        assert "y" in cache

    def test_size_counts_live_entries(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.size() == 2


class TestMemoizeTtl:
    def test_caches_result(self) -> None:
        call_count = {"n": 0}

        @memoize_ttl(ttl=60)
        def expensive(x: int) -> int:
            call_count["n"] += 1
            return x * 2

        assert expensive(5) == 10
        assert expensive(5) == 10
        assert call_count["n"] == 1

    def test_different_args_call_func_again(self) -> None:
        call_count = {"n": 0}

        @memoize_ttl(ttl=60)
        def add(a: int, b: int) -> int:
            call_count["n"] += 1
            return a + b

        add(1, 2)
        add(3, 4)
        assert call_count["n"] == 2

    def test_expired_entry_recalculates(self) -> None:
        call_count = {"n": 0}

        @memoize_ttl(ttl=0.01)
        def func(x: int) -> int:
            call_count["n"] += 1
            return x

        func(1)
        time.sleep(0.05)
        func(1)
        assert call_count["n"] == 2

    def test_wrapped_attribute_preserved(self) -> None:
        @memoize_ttl(ttl=60)
        def identity(x: int) -> int:
            return x

        assert hasattr(identity, "__wrapped__")
        assert hasattr(identity, "__cache__")

    @pytest.mark.parametrize("n", [1, 5, 10])
    def test_parametrized_cache_hits(self, n: int) -> None:
        call_count = {"c": 0}

        @memoize_ttl(ttl=60)
        def f(x: int) -> int:
            call_count["c"] += 1
            return x

        for _ in range(n):
            f(42)
        assert call_count["c"] == 1


class TestGetOrSet:
    def test_returns_existing_value(self) -> None:
        from app.cache_utils import TTLCache, get_or_set

        cache = TTLCache(ttl=60.0)
        cache.set("k", "existing")
        result = get_or_set(cache, "k", lambda: "new")
        assert result == "existing"

    def test_computes_and_stores_on_miss(self) -> None:
        from app.cache_utils import TTLCache, get_or_set

        cache = TTLCache(ttl=60.0)
        result = get_or_set(cache, "k", lambda: "computed")
        assert result == "computed"
        assert cache.get("k") == "computed"

    def test_factory_called_once_on_multiple_misses(self) -> None:
        from app.cache_utils import TTLCache, get_or_set

        cache = TTLCache(ttl=60.0)
        call_count = 0

        def factory() -> int:
            nonlocal call_count
            call_count += 1
            return 42

        get_or_set(cache, "k", factory)
        get_or_set(cache, "k", factory)
        assert call_count == 1


class TestInvalidatePrefix:
    def test_removes_matching_keys(self) -> None:
        from app.cache_utils import TTLCache, invalidate_prefix

        cache = TTLCache(ttl=60.0)
        cache.set("user:1", "a")
        cache.set("user:2", "b")
        cache.set("order:1", "c")
        removed = invalidate_prefix(cache, "user:")
        assert removed == 2
        assert cache.get("order:1") == "c"

    def test_no_matching_keys(self) -> None:
        from app.cache_utils import TTLCache, invalidate_prefix

        cache = TTLCache(ttl=60.0)
        cache.set("other:1", "x")
        removed = invalidate_prefix(cache, "user:")
        assert removed == 0

    def test_empty_cache(self) -> None:
        from app.cache_utils import TTLCache, invalidate_prefix

        cache = TTLCache(ttl=60.0)
        assert invalidate_prefix(cache, "prefix:") == 0

    @pytest.mark.parametrize(
        ("prefix", "expected_removed"),
        [("a:", 2), ("b:", 1), ("c:", 0)],
    )
    def test_parametrized(self, prefix: str, expected_removed: int) -> None:
        from app.cache_utils import TTLCache, invalidate_prefix

        cache = TTLCache(ttl=60.0)
        cache.set("a:1", 1)
        cache.set("a:2", 2)
        cache.set("b:1", 3)
        assert invalidate_prefix(cache, prefix) == expected_removed


class TestMemoize:
    def test_caches_result(self) -> None:
        from app.cache_utils import memoize

        call_count = [0]

        @memoize
        def expensive(x: int) -> int:
            call_count[0] += 1
            return x * 2

        assert expensive(5) == 10
        assert expensive(5) == 10
        assert call_count[0] == 1

    def test_different_args_computed_separately(self) -> None:
        from app.cache_utils import memoize

        @memoize
        def square(x: int) -> int:
            return x * x

        assert square(3) == 9
        assert square(4) == 16

    def test_cache_attribute_accessible(self) -> None:
        from app.cache_utils import memoize

        @memoize
        def identity(x: int) -> int:
            return x

        identity(1)
        assert hasattr(identity, "__cache__")

    def test_wrapped_attribute_points_to_original(self) -> None:
        from app.cache_utils import memoize

        def original(x: int) -> int:
            return x

        wrapped = memoize(original)
        assert wrapped.__wrapped__ is original


class TestTTLCacheEdgeCases:
    def test_set_stores_none_value(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("null_key", None)
        assert cache.get("null_key", "sentinel") is None

    def test_delete_nonexistent_key_returns_false(self) -> None:
        cache = TTLCache(ttl=60)
        assert cache.delete("ghost") is False

    def test_delete_existing_key_returns_true(self) -> None:
        cache = TTLCache(ttl=60)
        cache.set("x", 1)
        assert cache.delete("x") is True

    def test_len_includes_all_stored_entries(self) -> None:
        cache = TTLCache(ttl=60)
        for i in range(5):
            cache.set(str(i), i)
        assert len(cache) == 5

    def test_clear_empties_all_entries(self) -> None:
        cache = TTLCache(ttl=60)
        for i in range(3):
            cache.set(str(i), i)
        cache.clear()
        assert len(cache) == 0

    @pytest.mark.parametrize(
        "key,value",
        [
            ("str_key", "string_value"),
            ("int_key", 42),
            ("list_key", [1, 2, 3]),
            ("dict_key", {"a": 1}),
        ],
    )
    def test_various_value_types(self, key: str, value: object) -> None:
        cache = TTLCache(ttl=60)
        cache.set(key, value)
        assert cache.get(key) == value

    def test_max_size_evicts_oldest_on_overflow(self) -> None:
        cache = TTLCache(ttl=60, max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        assert len(cache) == 2
        assert cache.get("c") == 3


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keys,expected_len",
    [
        (["a", "b", "c"], 3),
        (["x"], 1),
        ([], 0),
    ],
)
def test_ttl_cache_len_parametrized(keys: list, expected_len: int) -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    for k in keys:
        cache.set(k, 1)
    assert len(cache) == expected_len


def test_ttl_cache_get_missing_returns_none() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    assert cache.get("missing") is None


def test_ttl_cache_get_missing_returns_default() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    assert cache.get("missing", default="fallback") == "fallback"


def test_ttl_cache_delete_removes_key() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    cache.set("x", 42)
    cache.delete("x")
    assert cache.get("x") is None


def test_invalidate_prefix_removes_matching_keys() -> None:
    from app.cache_utils import TTLCache, invalidate_prefix

    cache = TTLCache(ttl=60)
    cache.set("user:1", "alice")
    cache.set("user:2", "bob")
    cache.set("session:1", "token")
    removed = invalidate_prefix(cache, "user:")
    assert removed == 2
    assert cache.get("session:1") == "token"


def test_get_or_set_calls_factory_on_miss() -> None:
    from app.cache_utils import TTLCache, get_or_set

    cache = TTLCache(ttl=60)
    result = get_or_set(cache, "key", lambda: 99)
    assert result == 99


def test_get_or_set_returns_cached_on_hit() -> None:
    from app.cache_utils import TTLCache, get_or_set

    cache = TTLCache(ttl=60)
    cache.set("key", 42)
    result = get_or_set(cache, "key", lambda: 99)
    assert result == 42


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_ttl_cache_contains_missing_key() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    assert "missing" not in cache


def test_ttl_cache_contains_present_key() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    cache.set("x", 1)
    assert "x" in cache


def test_ttl_cache_len_includes_expired() -> None:
    import time

    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=0.01)
    cache.set("a", 1)
    time.sleep(0.02)
    assert len(cache) == 1


def test_ttl_cache_size_excludes_expired() -> None:
    import time

    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=0.01)
    cache.set("a", 1)
    time.sleep(0.02)
    assert cache.size() == 0


def test_ttl_cache_iter_returns_non_expired_keys() -> None:
    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=60)
    cache.set("a", 1)
    cache.set("b", 2)
    keys = list(cache)
    assert set(keys) == {"a", "b"}


def test_ttl_cache_evict_expired_returns_count() -> None:
    import time

    from app.cache_utils import TTLCache

    cache = TTLCache(ttl=0.01)
    cache.set("a", 1)
    cache.set("b", 2)
    time.sleep(0.02)
    removed = cache.evict_expired()
    assert removed == 2
