"""Extended tests for price-prophet demand elasticity utilities."""

from __future__ import annotations

import pytest

from app.pricing.elasticity import (
    apply_elasticity,
    estimate_elasticity,
    is_elastic,
    optimal_price_direction,
    price_sensitivity_index,
    revenue_at_price,
)

# ---------------------------------------------------------------------------
# estimate_elasticity
# ---------------------------------------------------------------------------


def test_estimate_elasticity_mismatched_lengths():
    assert estimate_elasticity([1.0, 2.0], [3.0]) == 0.0


def test_estimate_elasticity_too_few_points():
    assert estimate_elasticity([1.0], [5.0]) == 0.0


def test_estimate_elasticity_all_zeros_filtered():
    # Non-positive values filtered out → fewer than 2 valid pairs
    assert estimate_elasticity([0.0, -1.0], [5.0, 6.0]) == 0.0


def test_estimate_elasticity_constant_prices():
    # Zero variance in prices → 0.0
    assert estimate_elasticity([5.0, 5.0, 5.0], [10.0, 9.0, 8.0]) == 0.0


def test_estimate_elasticity_typical_negative():
    prices = [10.0, 12.0, 15.0, 20.0]
    demands = [100.0, 85.0, 65.0, 40.0]
    e = estimate_elasticity(prices, demands)
    assert e < 0.0  # higher price → lower demand


def test_estimate_elasticity_returns_float():
    e = estimate_elasticity([5.0, 10.0, 15.0], [300.0, 200.0, 150.0])
    assert isinstance(e, float)


# ---------------------------------------------------------------------------
# apply_elasticity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "base_demand,base_price,new_price,elasticity,expected",
    [
        (100.0, 10.0, 10.0, -1.5, 100.0),  # same price → same demand
        (100.0, 10.0, 20.0, -1.0, 50.0),  # price doubles with unit elasticity → half demand
    ],
)
def test_apply_elasticity_known_values(base_demand, base_price, new_price, elasticity, expected):
    result = apply_elasticity(base_demand, base_price, new_price, elasticity)
    assert result == pytest.approx(expected, rel=1e-3)


def test_apply_elasticity_zero_base_price():
    assert apply_elasticity(100.0, 0.0, 10.0, -1.0) == 0.0


def test_apply_elasticity_zero_new_price():
    assert apply_elasticity(100.0, 10.0, 0.0, -1.0) == 0.0


def test_apply_elasticity_positive_demand():
    result = apply_elasticity(50.0, 5.0, 8.0, -0.5)
    assert result > 0.0


# ---------------------------------------------------------------------------
# is_elastic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "elasticity,expected",
    [
        (-2.0, True),
        (-1.5, True),
        (-0.8, False),
        (0.5, False),
        (1.5, True),
    ],
)
def test_is_elastic(elasticity, expected):
    assert is_elastic(elasticity) == expected


def test_is_elastic_unit():
    assert not is_elastic(1.0)
    assert not is_elastic(-1.0)


# ---------------------------------------------------------------------------
# revenue_at_price
# ---------------------------------------------------------------------------


def test_revenue_at_price_zero_price():
    assert revenue_at_price(0.0, 100.0, 10.0, -1.0) == 0.0


def test_revenue_at_price_positive():
    rev = revenue_at_price(12.0, 100.0, 10.0, -1.0)
    assert rev > 0.0


def test_revenue_at_price_base_equals_new():
    rev = revenue_at_price(10.0, 100.0, 10.0, -2.0)
    assert rev == pytest.approx(10.0 * 100.0, rel=1e-3)


# ---------------------------------------------------------------------------
# optimal_price_direction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "elasticity,direction",
    [
        (-1.5, "lower"),
        (-0.5, "raise"),
        (-1.0, "hold"),
        (1.5, "lower"),
        (0.5, "raise"),
    ],
)
def test_optimal_price_direction(elasticity, direction):
    assert optimal_price_direction(10.0, elasticity) == direction


# ---------------------------------------------------------------------------
# price_sensitivity_index
# ---------------------------------------------------------------------------


def test_price_sensitivity_index_in_range():
    prices = [5.0, 8.0, 12.0, 20.0]
    demands = [200.0, 150.0, 100.0, 60.0]
    psi = price_sensitivity_index(prices, demands, reference_price=10.0)
    assert 0.0 <= psi <= 1.0


def test_price_sensitivity_index_empty_returns_zero():
    psi = price_sensitivity_index([], [], 10.0)
    assert psi == 0.0
