"""Extended tests for price-prophet app/pricing/constraints.py (batch 3)."""

from __future__ import annotations

import pytest

from app.pricing.constraints import (
    PricingConstraints,
    apply_constraints,
    batch_apply_constraints,
    constraint_headroom,
    violates_constraints,
)


@pytest.fixture
def default_constraints() -> PricingConstraints:
    return PricingConstraints()


@pytest.fixture
def tight_constraints() -> PricingConstraints:
    return PricingConstraints(min_price=10.0, max_price=200.0, max_change_pct=10.0)


class TestApplyConstraints:
    def test_price_in_range_unchanged(self, default_constraints: PricingConstraints) -> None:
        result = apply_constraints(100.0, 100.0, default_constraints)
        assert result == pytest.approx(100.0)

    def test_price_above_max_clipped(self, tight_constraints: PricingConstraints) -> None:
        result = apply_constraints(300.0, 100.0, tight_constraints)
        assert result <= 200.0

    def test_price_below_min_clipped(self, tight_constraints: PricingConstraints) -> None:
        result = apply_constraints(5.0, 100.0, tight_constraints)
        assert result >= 10.0

    def test_max_change_pct_upper(self, tight_constraints: PricingConstraints) -> None:
        result = apply_constraints(200.0, 100.0, tight_constraints)
        assert result <= 110.0

    def test_max_change_pct_lower(self, tight_constraints: PricingConstraints) -> None:
        result = apply_constraints(50.0, 100.0, tight_constraints)
        assert result >= 90.0

    def test_zero_base_price_skips_change_constraint(
        self, default_constraints: PricingConstraints
    ) -> None:
        result = apply_constraints(50.0, 0.0, default_constraints)
        assert result == pytest.approx(50.0)

    def test_exact_boundary_ok(self, tight_constraints: PricingConstraints) -> None:
        result = apply_constraints(110.0, 100.0, tight_constraints)
        assert result == pytest.approx(110.0)

    @pytest.mark.parametrize(
        "price,base,expected_max",
        [
            (1000.0, 100.0, 150.0),
            (50.0, 100.0, 100.0),
        ],
    )
    def test_parametrised_clipping(
        self, price: float, base: float, expected_max: float
    ) -> None:
        c = PricingConstraints(max_change_pct=50.0)
        result = apply_constraints(price, base, c)
        assert result <= expected_max


class TestViolatesConstraints:
    def test_valid_price_no_violation(self, default_constraints: PricingConstraints) -> None:
        assert violates_constraints(100.0, 100.0, default_constraints) is False

    def test_above_max_price_violation(self, tight_constraints: PricingConstraints) -> None:
        assert violates_constraints(201.0, 100.0, tight_constraints) is True

    def test_below_min_price_violation(self, tight_constraints: PricingConstraints) -> None:
        assert violates_constraints(9.0, 100.0, tight_constraints) is True

    def test_exceeds_change_pct_violation(self, tight_constraints: PricingConstraints) -> None:
        assert violates_constraints(115.0, 100.0, tight_constraints) is True

    def test_zero_base_price_no_change_check(self, default_constraints: PricingConstraints) -> None:
        assert violates_constraints(50.0, 0.0, default_constraints) is False

    def test_exact_max_change_no_violation(self, tight_constraints: PricingConstraints) -> None:
        assert violates_constraints(110.0, 100.0, tight_constraints) is False


class TestConstraintHeadroom:
    def test_room_to_min(self, default_constraints: PricingConstraints) -> None:
        result = constraint_headroom(50.0, default_constraints)
        assert result["room_to_min"] == pytest.approx(50.0 - 0.01, abs=0.01)

    def test_room_to_max(self, default_constraints: PricingConstraints) -> None:
        result = constraint_headroom(50.0, default_constraints)
        assert result["room_to_max"] == pytest.approx(99_999.0 - 50.0, abs=0.01)

    def test_at_min_price_room_to_min_zero(self, tight_constraints: PricingConstraints) -> None:
        result = constraint_headroom(10.0, tight_constraints)
        assert result["room_to_min"] == pytest.approx(0.0)

    def test_at_max_price_room_to_max_zero(self, tight_constraints: PricingConstraints) -> None:
        result = constraint_headroom(200.0, tight_constraints)
        assert result["room_to_max"] == pytest.approx(0.0)

    def test_headroom_keys_present(self, default_constraints: PricingConstraints) -> None:
        result = constraint_headroom(100.0, default_constraints)
        assert "room_to_min" in result
        assert "room_to_max" in result


class TestBatchApplyConstraints:
    def test_empty_list(self, default_constraints: PricingConstraints) -> None:
        result = batch_apply_constraints([], default_constraints)
        assert result == []

    def test_all_valid_unchanged(self, tight_constraints: PricingConstraints) -> None:
        prices = [100.0, 105.0, 95.0]
        result = batch_apply_constraints(prices, tight_constraints, base_price=100.0)
        for r in result:
            assert tight_constraints.min_price <= r <= tight_constraints.max_price

    def test_length_preserved(self, default_constraints: PricingConstraints) -> None:
        prices = [10.0, 20.0, 30.0, 40.0]
        result = batch_apply_constraints(prices, default_constraints)
        assert len(result) == 4

    def test_exceeding_prices_clipped(self, tight_constraints: PricingConstraints) -> None:
        prices = [300.0, 400.0]
        result = batch_apply_constraints(prices, tight_constraints, base_price=100.0)
        assert all(r <= 200.0 for r in result)
