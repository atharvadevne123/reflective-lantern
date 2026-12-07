"""Third extended batch of tests for price-prophet demand elasticity utilities."""

from __future__ import annotations

import pytest

from app.pricing.elasticity import (
    apply_elasticity,
    estimate_elasticity,
    is_elastic,
    optimal_price_direction,
    revenue_at_price,
)


class TestEstimateElasticity:
    def test_fewer_than_two_valid_points_returns_zero(self):
        assert estimate_elasticity([1.0], [100.0]) == 0.0

    def test_mismatched_lengths_returns_zero(self):
        assert estimate_elasticity([1.0, 2.0], [100.0]) == 0.0

    def test_negative_prices_excluded(self):
        result = estimate_elasticity([-1.0, 1.0, 2.0], [100.0, 90.0, 80.0])
        assert isinstance(result, float)

    def test_elastic_negative_slope(self):
        prices = [1.0, 2.0, 4.0, 8.0]
        demands = [100.0, 50.0, 25.0, 12.5]
        result = estimate_elasticity(prices, demands)
        assert result < 0

    def test_inelastic_less_than_minus_one(self):
        prices = [1.0, 2.0, 4.0, 8.0]
        demands = [100.0, 50.0, 25.0, 12.5]
        result = estimate_elasticity(prices, demands)
        assert abs(result) > 0

    def test_all_zero_prices_returns_zero(self):
        result = estimate_elasticity([0.0, 0.0], [100.0, 50.0])
        assert result == 0.0

    def test_returns_float(self):
        result = estimate_elasticity([1.0, 2.0, 3.0], [100.0, 90.0, 80.0])
        assert isinstance(result, float)


class TestApplyElasticity:
    def test_same_price_unchanged_demand(self):
        result = apply_elasticity(100.0, 10.0, 10.0, -1.5)
        assert result == pytest.approx(100.0)

    def test_zero_base_price_returns_zero(self):
        result = apply_elasticity(100.0, 0.0, 10.0, -1.5)
        assert result == 0.0

    def test_zero_new_price_returns_zero(self):
        result = apply_elasticity(100.0, 10.0, 0.0, -1.5)
        assert result == 0.0

    def test_higher_price_lowers_demand_elastic(self):
        result = apply_elasticity(100.0, 10.0, 15.0, -2.0)
        assert result < 100.0

    def test_lower_price_raises_demand_elastic(self):
        result = apply_elasticity(100.0, 10.0, 5.0, -2.0)
        assert result > 100.0

    def test_inelastic_smaller_demand_change(self):
        elastic = apply_elasticity(100.0, 10.0, 15.0, -2.0)
        inelastic = apply_elasticity(100.0, 10.0, 15.0, -0.5)
        assert inelastic > elastic


class TestIsElastic:
    def test_elastic(self):
        assert is_elastic(-1.5) is True

    def test_inelastic(self):
        assert is_elastic(-0.5) is False

    def test_unit_elastic_not_elastic(self):
        assert is_elastic(-1.0) is False

    def test_positive_elastic(self):
        assert is_elastic(2.0) is True

    @pytest.mark.parametrize(
        "e,expected",
        [
            (-2.0, True),
            (-1.5, True),
            (-1.0, False),
            (-0.5, False),
            (0.0, False),
        ],
    )
    def test_various_values(self, e, expected):
        assert is_elastic(e) is expected


class TestRevenueAtPrice:
    def test_zero_price_returns_zero(self):
        assert revenue_at_price(0.0, 100.0, 10.0, -1.5) == 0.0

    def test_zero_base_price_returns_zero(self):
        assert revenue_at_price(10.0, 100.0, 0.0, -1.5) == 0.0

    def test_positive_revenue(self):
        result = revenue_at_price(10.0, 100.0, 10.0, -1.5)
        assert result > 0.0

    def test_same_price_base_revenue(self):
        result = revenue_at_price(10.0, 100.0, 10.0, -1.5)
        assert result == pytest.approx(10.0 * 100.0)

    def test_returns_float(self):
        result = revenue_at_price(10.0, 100.0, 10.0, -1.0)
        assert isinstance(result, float)


class TestOptimalPriceDirection:
    def test_elastic_suggests_lower(self):
        assert optimal_price_direction(10.0, -1.5) == "lower"

    def test_inelastic_suggests_raise(self):
        assert optimal_price_direction(10.0, -0.5) == "raise"

    def test_unit_elastic_hold(self):
        assert optimal_price_direction(10.0, -1.0) == "hold"

    def test_positive_elastic_lower(self):
        assert optimal_price_direction(10.0, 1.5) == "lower"

    @pytest.mark.parametrize(
        "elasticity,expected",
        [
            (-2.0, "lower"),
            (-0.3, "raise"),
            (-1.0, "hold"),
        ],
    )
    def test_various_elasticities(self, elasticity, expected):
        assert optimal_price_direction(10.0, elasticity) == expected
