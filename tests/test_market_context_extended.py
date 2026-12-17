"""Extended tests for market_context module."""

from __future__ import annotations

import pytest

from app.market_context import (
    affordability_index,
    dom_classification,
    price_per_sqft,
)


def test_price_per_sqft_basic() -> None:
    result = price_per_sqft(300000.0, 1500.0)
    assert result == 200.0


def test_price_per_sqft_zero_sqft() -> None:
    assert price_per_sqft(100000.0, 0.0) == 0.0


def test_price_per_sqft_zero_value() -> None:
    assert price_per_sqft(0.0, 1500.0) == 0.0


def test_price_per_sqft_negative_value() -> None:
    with pytest.raises(ValueError):
        price_per_sqft(-100.0, 1500.0)


def test_price_per_sqft_negative_sqft() -> None:
    with pytest.raises(ValueError):
        price_per_sqft(100000.0, -100.0)


def test_dom_classification_fast() -> None:
    assert dom_classification(5) == "fast"
    assert dom_classification(0) == "fast"
    assert dom_classification(13) == "fast"


def test_dom_classification_normal() -> None:
    assert dom_classification(14) == "normal"
    assert dom_classification(30) == "normal"
    assert dom_classification(60) == "normal"


def test_dom_classification_slow() -> None:
    assert dom_classification(61) == "slow"
    assert dom_classification(90) == "slow"


def test_affordability_index_dict_form() -> None:
    result = affordability_index(300000.0)
    assert isinstance(result, dict)
    assert "monthly_payment" in result
    assert "pct_income" in result
    assert "is_affordable" in result


def test_affordability_index_numeric_form() -> None:
    result = affordability_index(300000.0, 80000.0)
    assert isinstance(result, float)


def test_affordability_index_negative_value() -> None:
    with pytest.raises(ValueError):
        affordability_index(-100.0, 80000.0)


def test_affordability_index_zero_income() -> None:
    with pytest.raises(ValueError):
        affordability_index(300000.0, 0.0)


def test_affordability_affordable() -> None:
    result = affordability_index(100000.0, annual_income=200000.0)
    assert isinstance(result, dict)
    assert result["is_affordable"] is True


def test_affordability_not_affordable() -> None:
    result = affordability_index(2000000.0, annual_income=50000.0)
    assert isinstance(result, dict)
    assert result["is_affordable"] is False
