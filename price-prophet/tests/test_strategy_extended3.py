"""Third extended batch of tests for price-prophet pricing strategies."""

from __future__ import annotations

import pytest

from app.pricing.strategy import (
    PricingStrategy,
    apply_strategy,
)


class TestPricingStrategyEnum:
    def test_all_strategies_exist(self):
        expected = {"PENETRATION", "PREMIUM", "COMPETITIVE", "DYNAMIC", "SKIMMING", "COST_PLUS"}
        actual = {s.name for s in PricingStrategy}
        assert actual == expected

    def test_strategy_values_strings(self):
        for s in PricingStrategy:
            assert isinstance(s.value, str)

    def test_penetration_value(self):
        assert PricingStrategy.PENETRATION.value == "penetration"

    def test_premium_value(self):
        assert PricingStrategy.PREMIUM.value == "premium"


class TestApplyStrategyPenetration:
    def test_reduces_price(self):
        result = apply_strategy(100.0, PricingStrategy.PENETRATION)
        assert result == pytest.approx(85.0)

    def test_proportional(self):
        r1 = apply_strategy(100.0, PricingStrategy.PENETRATION)
        r2 = apply_strategy(200.0, PricingStrategy.PENETRATION)
        assert r2 == pytest.approx(2 * r1)

    def test_returns_float(self):
        result = apply_strategy(100.0, PricingStrategy.PENETRATION)
        assert isinstance(result, float)

    @pytest.mark.parametrize("price", [50.0, 100.0, 500.0])
    def test_various_prices(self, price):
        result = apply_strategy(price, PricingStrategy.PENETRATION)
        assert result == pytest.approx(price * 0.85)


class TestApplyStrategyPremium:
    def test_increases_price(self):
        result = apply_strategy(100.0, PricingStrategy.PREMIUM)
        assert result == pytest.approx(125.0)

    @pytest.mark.parametrize("price", [80.0, 100.0, 300.0])
    def test_various_prices(self, price):
        result = apply_strategy(price, PricingStrategy.PREMIUM)
        assert result == pytest.approx(price * 1.25)


class TestApplyStrategyCompetitive:
    def test_undercuts_competitor(self):
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=120.0)
        assert result == pytest.approx(118.8)

    def test_no_competitor_returns_base(self):
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=None)
        assert result == pytest.approx(100.0)

    def test_zero_competitor_returns_base(self):
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=0.0)
        assert result == pytest.approx(100.0)

    def test_competitor_less_than_base(self):
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=80.0)
        assert result == pytest.approx(79.2)


class TestApplyStrategyDynamic:
    def test_elastic_lowers_price(self):
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-2.0)
        assert result == pytest.approx(95.0)

    def test_inelastic_raises_price(self):
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-0.5)
        assert result == pytest.approx(105.0)

    def test_exactly_unit_elastic_raises(self):
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-1.0)
        assert result == pytest.approx(105.0)


class TestApplyStrategySkimmingAndCostPlus:
    def test_skimming_raises_30_pct(self):
        result = apply_strategy(100.0, PricingStrategy.SKIMMING)
        assert result == pytest.approx(130.0)

    def test_cost_plus_raises_30_pct(self):
        result = apply_strategy(100.0, PricingStrategy.COST_PLUS)
        assert result == pytest.approx(130.0)

    def test_penetration_lower_than_skimming(self):
        p = apply_strategy(100.0, PricingStrategy.PENETRATION)
        s = apply_strategy(100.0, PricingStrategy.SKIMMING)
        assert p < s

    def test_penetration_lower_than_premium(self):
        p = apply_strategy(100.0, PricingStrategy.PENETRATION)
        pr = apply_strategy(100.0, PricingStrategy.PREMIUM)
        assert p < pr
