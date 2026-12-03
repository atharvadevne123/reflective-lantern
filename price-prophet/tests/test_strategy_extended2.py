"""Extended tests for price-prophet app/pricing/strategy.py (batch 2)."""

from __future__ import annotations

import pytest

from app.pricing.strategy import PricingStrategy, apply_strategy


class TestPricingStrategyEnumExtended:
    def test_all_expected_values(self) -> None:
        values = {s.value for s in PricingStrategy}
        assert "penetration" in values
        assert "premium" in values
        assert "competitive" in values
        assert "dynamic" in values
        assert "skimming" in values
        assert "cost_plus" in values

    def test_six_strategies(self) -> None:
        assert len(PricingStrategy) == 6

    def test_enum_members_unique(self) -> None:
        values = [s.value for s in PricingStrategy]
        assert len(values) == len(set(values))


class TestApplyStrategyExtended:
    def test_penetration_reduces_price(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.PENETRATION)
        assert result < 100.0

    def test_penetration_15pct_reduction(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.PENETRATION)
        assert result == pytest.approx(85.0)

    def test_premium_increases_price(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.PREMIUM)
        assert result > 100.0

    def test_premium_25pct_increase(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.PREMIUM)
        assert result == pytest.approx(125.0)

    def test_competitive_uses_competitor_price(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=90.0)
        assert result == pytest.approx(89.1)

    def test_competitive_no_competitor_uses_base(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=None)
        assert result == pytest.approx(100.0)

    def test_competitive_zero_competitor_uses_base(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.COMPETITIVE, competitor_price=0.0)
        assert result == pytest.approx(100.0)

    def test_dynamic_elastic_reduces_price(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-2.0)
        assert result < 100.0

    def test_dynamic_inelastic_raises_price(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-0.5)
        assert result > 100.0

    def test_dynamic_elastic_5pct_reduction(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-2.0)
        assert result == pytest.approx(95.0)

    def test_dynamic_inelastic_5pct_increase(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.DYNAMIC, elasticity=-0.5)
        assert result == pytest.approx(105.0)

    def test_skimming_increases_price_30pct(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.SKIMMING)
        assert result == pytest.approx(130.0)

    def test_cost_plus_increases_price_30pct(self) -> None:
        result = apply_strategy(100.0, PricingStrategy.COST_PLUS)
        assert result == pytest.approx(130.0)

    def test_result_is_rounded_to_2_dp(self) -> None:
        result = apply_strategy(33.33, PricingStrategy.PENETRATION)
        assert round(result, 2) == result

    @pytest.mark.parametrize("base", [1.0, 10.0, 50.0, 100.0, 999.99])
    def test_penetration_always_reduces(self, base: float) -> None:
        assert apply_strategy(base, PricingStrategy.PENETRATION) < base

    @pytest.mark.parametrize("base", [1.0, 10.0, 50.0, 100.0, 999.99])
    def test_premium_always_increases(self, base: float) -> None:
        assert apply_strategy(base, PricingStrategy.PREMIUM) > base
