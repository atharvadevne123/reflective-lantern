"""Utility function tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.utils import (
    build_emission_breakdown,
    clamp,
    compute_input_hash,
    format_co2,
    safe_divide,
)


def test_compute_input_hash_deterministic():
    h1 = compute_input_hash({"a": 1, "b": 2})
    h2 = compute_input_hash({"b": 2, "a": 1})
    assert h1 == h2


def test_compute_input_hash_length():
    h = compute_input_hash({"x": 42})
    assert len(h) == 16


def test_safe_divide_normal():
    assert safe_divide(10.0, 2.0) == pytest.approx(5.0)


def test_safe_divide_zero_denominator():
    assert safe_divide(10.0, 0.0) == 0.0


def test_safe_divide_custom_default():
    assert safe_divide(5.0, 0.0, default=-1.0) == -1.0


@pytest.mark.parametrize(
    "value,low,high,expected",
    [
        (0.5, 0, 1, 0.5),
        (-1.0, 0, 1, 0.0),
        (2.0, 0, 1, 1.0),
        (5, 1, 10, 5),
    ],
)
def test_clamp(value, low, high, expected):
    assert clamp(value, low, high) == expected


def test_format_co2_tonnes():
    result = format_co2(5000)
    assert "t" in result
    assert "5.0" in result


def test_format_co2_kg():
    result = format_co2(500)
    assert "kg" in result
    assert "500" in result


def test_build_emission_breakdown_keys():
    result = build_emission_breakdown(50, 2, 300, 35, 5, 2)
    assert set(result.keys()) == {"transport", "flights", "electricity", "natural_gas", "food"}


def test_build_emission_breakdown_all_positive():
    result = build_emission_breakdown(50, 2, 300, 35, 5, 2)
    assert all(v >= 0 for v in result.values())


def test_build_emission_breakdown_zero_inputs():
    result = build_emission_breakdown(0, 0, 0, 0, 0, 0)
    assert all(v == 0 for v in result.values())
