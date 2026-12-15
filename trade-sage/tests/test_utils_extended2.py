"""Extended utility tests for Trade-Sage — batch 2."""

from __future__ import annotations

import pytest

from app.utils import (
    clamp,
    flatten_dict,
    hash_payload,
    percentage_change,
    safe_round,
    truncate_string,
)


def test_safe_round_none_returns_none():
    assert safe_round(None) is None


def test_safe_round_zero_returns_zero():
    assert safe_round(0.0) == 0.0


def test_safe_round_respects_ndigits():
    result = safe_round(3.141592653, ndigits=2)
    assert result == pytest.approx(3.14, abs=1e-6)


def test_flatten_dict_single_level():
    d = {"a": 1, "b": 2}
    result = flatten_dict(d)
    assert result == {"a": 1, "b": 2}


def test_flatten_dict_nested():
    d = {"a": {"b": 1, "c": 2}, "d": 3}
    result = flatten_dict(d)
    assert result == {"a.b": 1, "a.c": 2, "d": 3}


def test_flatten_dict_deep_nesting():
    d = {"x": {"y": {"z": 42}}}
    result = flatten_dict(d)
    assert result == {"x.y.z": 42}


def test_flatten_dict_empty():
    assert flatten_dict({}) == {}


def test_hash_payload_returns_16_chars():
    h = hash_payload("test-payload")
    assert len(h) == 16


def test_hash_payload_deterministic():
    assert hash_payload("abc") == hash_payload("abc")


def test_hash_payload_different_inputs_differ():
    assert hash_payload("abc") != hash_payload("xyz")


def test_clamp_within_range():
    assert clamp(5.0, 0.0, 10.0) == 5.0


def test_clamp_below_lo():
    assert clamp(-5.0, 0.0, 10.0) == 0.0


def test_clamp_above_hi():
    assert clamp(15.0, 0.0, 10.0) == 10.0


def test_clamp_at_boundary_lo():
    assert clamp(0.0, 0.0, 10.0) == 0.0


def test_clamp_at_boundary_hi():
    assert clamp(10.0, 0.0, 10.0) == 10.0


def test_truncate_string_no_truncation_needed():
    assert truncate_string("short", max_len=20) == "short"


def test_truncate_string_truncates_long_string():
    result = truncate_string("a" * 100, max_len=10, suffix="...")
    assert len(result) <= 10
    assert result.endswith("...")


def test_truncate_string_exactly_max_len_no_truncation():
    text = "a" * 10
    assert truncate_string(text, max_len=10) == text


def test_percentage_change_positive():
    result = percentage_change(100.0, 110.0)
    assert result == pytest.approx(10.0, abs=1e-4)


def test_percentage_change_negative():
    result = percentage_change(100.0, 90.0)
    assert result == pytest.approx(-10.0, abs=1e-4)


def test_percentage_change_zero_old_returns_none():
    assert percentage_change(0.0, 100.0) is None


def test_percentage_change_no_change_returns_zero():
    result = percentage_change(50.0, 50.0)
    assert result == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    "lo,hi,value,expected",
    [
        (0, 1, 0.5, 0.5),
        (0, 1, -1.0, 0.0),
        (0, 1, 2.0, 1.0),
        (-5, 5, 0, 0),
    ],
)
def test_clamp_parametrised(lo: float, hi: float, value: float, expected: float):
    assert clamp(value, lo, hi) == pytest.approx(expected, abs=1e-9)
