"""Extended tests for price-prophet app/pricing/elasticity.py (batch 2)."""

from __future__ import annotations

import pytest

from app.pricing.elasticity import (
    apply_elasticity,
    estimate_elasticity,
    is_elastic,
    optimal_price_direction,
    revenue_at_price,
)


class TestEstimateElasticityExtended:
    def test_perfectly_inelastic_returns_near_zero(self) -> None:
        # Demand doesn't change despite price change
        prices = [10.0, 20.0, 30.0]
        demands = [100.0, 100.0, 100.0]
        result = estimate_elasticity(prices, demands)
        assert abs(result) < 0.1

    def test_negative_demand_excluded(self) -> None:
        # Negative demands are invalid; should be treated as missing
        result = estimate_elasticity([10.0, 20.0], [-5.0, 100.0])
        assert result == 0.0

    def test_all_prices_valid_uses_all_pairs(self) -> None:
        prices = [1.0, 2.0, 3.0, 4.0]
        demands = [100.0, 50.0, 33.3, 25.0]
        result = estimate_elasticity(prices, demands)
        assert isinstance(result, float)

    def test_returns_float(self) -> None:
        result = estimate_elasticity([10.0, 20.0, 30.0], [100.0, 70.0, 50.0])
        assert isinstance(result, float)


class TestApplyElasticityExtended:
    def test_same_price_returns_base_demand(self) -> None:
        result = apply_elasticity(100.0, 10.0, 10.0, elasticity=-1.5)
        assert result == pytest.approx(100.0)

    def test_zero_base_price_returns_base_demand(self) -> None:
        result = apply_elasticity(100.0, 0.0, 10.0, elasticity=-1.5)
        assert result == pytest.approx(100.0)

    def test_zero_new_price_returns_base_demand(self) -> None:
        result = apply_elasticity(100.0, 10.0, 0.0, elasticity=-1.5)
        assert result == pytest.approx(100.0)

    def test_negative_base_price_returns_base_demand(self) -> None:
        result = apply_elasticity(100.0, -5.0, 10.0, elasticity=-1.5)
        assert result == pytest.approx(100.0)

    def test_price_increase_reduces_demand_elastic(self) -> None:
        # Elastic: raising price reduces demand
        result = apply_elasticity(100.0, 10.0, 15.0, elasticity=-2.0)
        assert result < 100.0

    def test_price_decrease_increases_demand_elastic(self) -> None:
        # Elastic: lowering price increases demand
        result = apply_elasticity(100.0, 10.0, 5.0, elasticity=-2.0)
        assert result > 100.0

    def test_inelastic_demand_smaller_response(self) -> None:
        # Inelastic: same price change → smaller demand swing
        inelastic = abs(apply_elasticity(100.0, 10.0, 15.0, elasticity=-0.5) - 100.0)
        elastic = abs(apply_elasticity(100.0, 10.0, 15.0, elasticity=-2.0) - 100.0)
        assert inelastic < elastic

    @pytest.mark.parametrize("elasticity", [-0.5, -1.0, -1.5, -2.0])
    def test_various_elasticities_non_negative(self, elasticity: float) -> None:
        result = apply_elasticity(100.0, 10.0, 12.0, elasticity=elasticity)
        assert result >= 0.0


class TestIsElasticExtended:
    @pytest.mark.parametrize(
        ("elasticity", "expected"),
        [
            (-2.0, True),
            (-1.5, True),
            (-1.001, True),
            (-1.0, False),
            (-0.999, False),
            (-0.5, False),
            (2.0, True),
            (0.5, False),
        ],
    )
    def test_boundary_values(self, elasticity: float, expected: bool) -> None:
        assert is_elastic(elasticity) is expected


class TestRevenueAtPriceExtended:
    def test_zero_price_returns_zero(self) -> None:
        assert revenue_at_price(0.0, 100.0, 10.0, -1.5) == pytest.approx(0.0)

    def test_zero_base_price_returns_zero(self) -> None:
        assert revenue_at_price(10.0, 100.0, 0.0, -1.5) == pytest.approx(0.0)

    def test_negative_price_returns_zero(self) -> None:
        assert revenue_at_price(-5.0, 100.0, 10.0, -1.5) == pytest.approx(0.0)

    def test_revenue_equals_price_times_demand(self) -> None:
        demand = apply_elasticity(100.0, 10.0, 15.0, -1.5)
        expected = 15.0 * demand
        result = revenue_at_price(15.0, 100.0, 10.0, -1.5)
        assert result == pytest.approx(expected, rel=1e-4)

    def test_returns_non_negative(self) -> None:
        result = revenue_at_price(12.0, 100.0, 10.0, -1.5)
        assert result >= 0.0


class TestOptimalPriceDirectionExtended:
    def test_elastic_suggests_lower(self) -> None:
        assert optimal_price_direction(10.0, -2.0) == "lower"

    def test_inelastic_suggests_raise(self) -> None:
        assert optimal_price_direction(10.0, -0.5) == "raise"

    def test_unit_elastic_suggests_hold(self) -> None:
        assert optimal_price_direction(10.0, -1.0) == "hold"

    def test_highly_elastic_still_lower(self) -> None:
        assert optimal_price_direction(10.0, -5.0) == "lower"

    def test_always_valid_direction(self) -> None:
        valid = {"lower", "raise", "hold"}
        for e in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
            assert optimal_price_direction(10.0, e) in valid
