"""Extended tests for signal-forge app/cache.py."""

from __future__ import annotations

import pytest

from app.cache import get_regime_label, get_risk_tier, lru_cached


class TestGetRegimeLabelExtended:
    def test_zero_is_bull(self) -> None:
        assert get_regime_label(0) == "bull"

    def test_one_is_bear(self) -> None:
        assert get_regime_label(1) == "bear"

    def test_two_is_sideways(self) -> None:
        assert get_regime_label(2) == "sideways"

    def test_three_is_volatile(self) -> None:
        assert get_regime_label(3) == "volatile"

    def test_unknown_index_returns_unknown(self) -> None:
        assert get_regime_label(99) == "unknown"

    def test_negative_returns_unknown(self) -> None:
        assert get_regime_label(-1) == "unknown"

    def test_returns_string(self) -> None:
        assert isinstance(get_regime_label(0), str)

    def test_cache_info_accessible(self) -> None:
        info = get_regime_label.cache_info()
        assert hasattr(info, "hits")
        assert hasattr(info, "misses")


class TestGetRiskTierExtended:
    def test_zero_is_low(self) -> None:
        assert get_risk_tier(0.0) == "low"

    def test_below_025_is_low(self) -> None:
        assert get_risk_tier(0.24) == "low"

    def test_025_is_moderate(self) -> None:
        assert get_risk_tier(0.25) == "moderate"

    def test_just_below_05_is_moderate(self) -> None:
        assert get_risk_tier(0.49) == "moderate"

    def test_05_is_high(self) -> None:
        assert get_risk_tier(0.5) == "high"

    def test_just_below_075_is_high(self) -> None:
        assert get_risk_tier(0.74) == "high"

    def test_075_is_critical(self) -> None:
        assert get_risk_tier(0.75) == "critical"

    def test_one_is_critical(self) -> None:
        assert get_risk_tier(1.0) == "critical"

    def test_returns_string(self) -> None:
        assert isinstance(get_risk_tier(0.5), str)

    @pytest.mark.parametrize(
        "score,expected",
        [
            (0.0, "low"),
            (0.1, "low"),
            (0.3, "moderate"),
            (0.6, "high"),
            (0.9, "critical"),
        ],
    )
    def test_tier_mapping(self, score: float, expected: str) -> None:
        assert get_risk_tier(score) == expected


class TestLruCachedExtended:
    def test_function_returns_correct_value(self) -> None:
        @lru_cached(maxsize=4)
        def add(a: int, b: int) -> int:
            return a + b

        assert add(1, 2) == 3

    def test_cache_clear_works(self) -> None:
        @lru_cached(maxsize=4)
        def identity(x: int) -> int:
            return x

        identity(5)
        identity.cache_clear()
        info = identity.cache_info()
        assert info.currsize == 0

    def test_repeated_calls_hit_cache(self) -> None:
        call_count = 0

        @lru_cached(maxsize=4)
        def counted(x: int) -> int:
            nonlocal call_count
            call_count += 1
            return x * 2

        counted(10)
        counted(10)
        counted(10)
        assert call_count == 1

    def test_different_args_not_cached_together(self) -> None:
        @lru_cached(maxsize=4)
        def square(x: int) -> int:
            return x * x

        assert square(3) == 9
        assert square(4) == 16

    def test_wrapper_preserves_name(self) -> None:
        @lru_cached(maxsize=4)
        def my_func(x: int) -> int:
            return x

        assert my_func.__name__ == "my_func"

    def test_cache_info_attribute_present(self) -> None:
        @lru_cached(maxsize=4)
        def fn(x: int) -> int:
            return x

        assert hasattr(fn, "cache_info")
