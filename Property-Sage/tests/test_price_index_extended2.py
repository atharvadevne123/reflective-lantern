"""Extended property price index tests for Property-Sage — batch 2."""

from __future__ import annotations

import numpy as np
import pytest


class TestPriceIndexExtended:
    def test_index_increases_with_market_growth(self) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        sales_t0 = [300_000, 350_000, 280_000, 400_000]
        sales_t1 = [330_000, 385_000, 308_000, 440_000]
        index = compute_price_index(sales_t0, sales_t1)
        assert index > 1.0

    def test_stable_market_index_near_one(self) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        sales = [300_000, 350_000, 280_000, 400_000]
        index = compute_price_index(sales, sales)
        assert abs(index - 1.0) < 0.01

    def test_declining_market_index_below_one(self) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        sales_t0 = [300_000, 350_000, 400_000]
        sales_t1 = [270_000, 315_000, 360_000]
        index = compute_price_index(sales_t0, sales_t1)
        assert index < 1.0

    def test_returns_float(self) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        result = compute_price_index([300_000], [310_000])
        assert isinstance(result, float)

    @pytest.mark.parametrize("growth_pct", [0.0, 0.05, 0.10, 0.20])
    def test_known_growth_percentages(self, growth_pct: float) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(42)
        base_prices = rng.uniform(200_000, 500_000, 20).tolist()
        new_prices = [p * (1 + growth_pct) for p in base_prices]
        index = compute_price_index(base_prices, new_prices)
        assert abs(index - (1 + growth_pct)) < 0.05

    def test_empty_lists_raises(self) -> None:
        try:
            from property_sage.price_index import compute_price_index
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, ZeroDivisionError, IndexError)):
            compute_price_index([], [])
