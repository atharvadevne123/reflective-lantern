"""Extended tests for price-prophet app/pricing/constraints.py (batch 2)."""

from __future__ import annotations

import pytest

from app.pricing.constraints import (
    PricingConstraints,
    apply_constraints,
    batch_apply_constraints,
    constraint_headroom,
    violates_constraints,
)


def _default() -> PricingConstraints:
    return PricingConstraints(min_price=1.0, max_price=1000.0, max_change_pct=50.0)


class TestApplyConstraintsExtended:
    def test_price_within_all_bounds_unchanged(self) -> None:
        c = _default()
        assert apply_constraints(100.0, 100.0, c) == pytest.approx(100.0)

    def test_price_above_max_clamped_to_max(self) -> None:
        c = _default()
        result = apply_constraints(2000.0, 100.0, c)
        assert result <= c.max_price

    def test_price_below_min_clamped_to_min(self) -> None:
        c = PricingConstraints(min_price=10.0, max_price=1000.0, max_change_pct=50.0)
        result = apply_constraints(0.0, 100.0, c)
        assert result >= c.min_price

    def test_max_change_pct_limits_increase(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=10000.0, max_change_pct=10.0)
        result = apply_constraints(200.0, 100.0, c)
        assert result <= 100.0 * 1.10 + 0.001

    def test_max_change_pct_limits_decrease(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=10000.0, max_change_pct=10.0)
        result = apply_constraints(50.0, 100.0, c)
        assert result >= 100.0 * 0.90 - 0.001

    def test_zero_base_price_skips_change_guard(self) -> None:
        c = _default()
        result = apply_constraints(500.0, 0.0, c)
        assert c.min_price <= result <= c.max_price

    def test_exact_max_change_allowed(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=10000.0, max_change_pct=50.0)
        result = apply_constraints(150.0, 100.0, c)
        assert result == pytest.approx(150.0)

    @pytest.mark.parametrize("candidate", [0.5, 50.0, 100.0, 200.0, 5000.0])
    def test_result_always_in_min_max_bounds(self, candidate: float) -> None:
        c = _default()
        result = apply_constraints(candidate, 100.0, c)
        assert c.min_price <= result <= c.max_price


class TestViolatesConstraintsExtended:
    def test_valid_price_no_violation(self) -> None:
        c = _default()
        assert violates_constraints(100.0, 100.0, c) is False

    def test_above_max_violates(self) -> None:
        c = _default()
        assert violates_constraints(2000.0, 100.0, c) is True

    def test_below_min_violates(self) -> None:
        c = PricingConstraints(min_price=5.0, max_price=1000.0)
        assert violates_constraints(1.0, 100.0, c) is True

    def test_exceeds_change_pct_violates(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=10000.0, max_change_pct=10.0)
        assert violates_constraints(200.0, 100.0, c) is True

    def test_at_max_no_violation(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=200.0, max_change_pct=100.0)
        assert violates_constraints(200.0, 100.0, c) is False

    def test_at_min_no_violation(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=1000.0, max_change_pct=100.0)
        assert violates_constraints(1.0, 100.0, c) is False

    def test_zero_base_price_only_abs_bounds(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=500.0, max_change_pct=10.0)
        assert violates_constraints(300.0, 0.0, c) is False


class TestConstraintHeadroomExtended:
    def test_room_to_min_and_max_present(self) -> None:
        c = _default()
        result = constraint_headroom(100.0, c)
        assert "room_to_min" in result
        assert "room_to_max" in result

    def test_at_min_room_to_min_zero(self) -> None:
        c = PricingConstraints(min_price=10.0, max_price=1000.0)
        result = constraint_headroom(10.0, c)
        assert result["room_to_min"] == pytest.approx(0.0)

    def test_at_max_room_to_max_zero(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=500.0)
        result = constraint_headroom(500.0, c)
        assert result["room_to_max"] == pytest.approx(0.0)

    def test_below_min_room_to_min_zero(self) -> None:
        c = PricingConstraints(min_price=10.0, max_price=1000.0)
        result = constraint_headroom(5.0, c)
        assert result["room_to_min"] == pytest.approx(0.0)

    def test_above_max_room_to_max_zero(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=100.0)
        result = constraint_headroom(200.0, c)
        assert result["room_to_max"] == pytest.approx(0.0)

    def test_room_values_non_negative(self) -> None:
        c = _default()
        for price in [0.5, 1.0, 100.0, 1000.0, 2000.0]:
            result = constraint_headroom(price, c)
            assert result["room_to_min"] >= 0.0
            assert result["room_to_max"] >= 0.0


class TestBatchApplyConstraintsExtended:
    def test_empty_list_returns_empty(self) -> None:
        assert batch_apply_constraints([], _default()) == []

    def test_all_prices_constrained(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=200.0)
        prices = [0.5, 100.0, 300.0]
        result = batch_apply_constraints(prices, c)
        for r in result:
            assert c.min_price <= r <= c.max_price

    def test_output_length_matches_input(self) -> None:
        c = _default()
        prices = [100.0, 200.0, 300.0, 400.0]
        result = batch_apply_constraints(prices, c)
        assert len(result) == len(prices)

    def test_valid_prices_pass_through_unchanged(self) -> None:
        c = PricingConstraints(min_price=1.0, max_price=10000.0, max_change_pct=50.0)
        prices = [100.0, 200.0, 300.0]
        result = batch_apply_constraints(prices, c, base_price=0.0)
        assert result == pytest.approx(prices)
