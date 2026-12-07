"""Tests for price_sensitivity_index() in price-prophet elasticity module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pricing.elasticity import price_sensitivity_index


class TestPriceSensitivityIndex:
    def test_returns_zero_on_empty(self) -> None:
        assert price_sensitivity_index([], [], reference_price=10.0) == 0.0

    def test_bounded_zero_one(self) -> None:
        prices = [1.0, 2.0, 3.0, 4.0, 5.0]
        demands = [100.0, 50.0, 33.0, 25.0, 20.0]
        result = price_sensitivity_index(prices, demands, reference_price=2.5)
        assert 0.0 <= result <= 1.0

    def test_insensitive_flat_demand(self) -> None:
        prices = [1.0, 2.0, 3.0]
        demands = [100.0, 100.0, 100.0]
        result = price_sensitivity_index(prices, demands, reference_price=2.0)
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_returns_float(self) -> None:
        prices = [10.0, 20.0, 30.0]
        demands = [200.0, 100.0, 50.0]
        result = price_sensitivity_index(prices, demands, reference_price=15.0)
        assert isinstance(result, float)
