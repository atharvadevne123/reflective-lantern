"""Extended tests for app.math_utils."""
from __future__ import annotations

import math
import pytest
from app.math_utils import (
    clamp,
    safe_divide,
    percent_change,
    round_to_decimals,
    linear_interpolate,
    moving_average,
    is_close,
    geometric_mean,
    harmonic_mean,
    normalize,
    safe_sqrt,
    log_base,
    variance,
    stddev,
    weighted_average,
)


class TestClamp:
    def test_below_low(self):
        assert clamp(-5.0, 0.0, 10.0) == 0.0

    def test_above_high(self):
        assert clamp(15.0, 0.0, 10.0) == 10.0

    def test_within_range(self):
        assert clamp(5.0, 0.0, 10.0) == 5.0

    def test_at_boundary(self):
        assert clamp(0.0, 0.0, 10.0) == 0.0
        assert clamp(10.0, 0.0, 10.0) == 10.0

    def test_invalid_bounds_raises(self):
        with pytest.raises(ValueError):
            clamp(5.0, 10.0, 0.0)


class TestSafeDivide:
    def test_normal_division(self):
        assert safe_divide(10.0, 4.0) == pytest.approx(2.5)

    def test_zero_denominator_returns_default(self):
        assert safe_divide(10.0, 0.0) == 0.0

    def test_custom_default(self):
        assert safe_divide(10.0, 0.0, default=-1.0) == -1.0

    def test_negative_values(self):
        assert safe_divide(-8.0, 2.0) == pytest.approx(-4.0)


class TestPercentChange:
    def test_increase(self):
        assert percent_change(100.0, 110.0) == pytest.approx(10.0)

    def test_decrease(self):
        assert percent_change(100.0, 90.0) == pytest.approx(-10.0)

    def test_zero_old_returns_zero(self):
        assert percent_change(0.0, 50.0) == 0.0

    def test_no_change(self):
        assert percent_change(50.0, 50.0) == pytest.approx(0.0)


class TestRoundToDecimals:
    def test_two_decimals(self):
        assert round_to_decimals(3.14159) == pytest.approx(3.14)

    def test_zero_decimals(self):
        assert round_to_decimals(3.7, 0) == 4.0

    def test_negative_value(self):
        assert round_to_decimals(-2.555, 2) == pytest.approx(-2.56, abs=1e-9)


class TestLinearInterpolate:
    def test_midpoint(self):
        assert linear_interpolate(0.0, 0.0, 10.0, 10.0, 5.0) == pytest.approx(5.0)

    def test_at_x0(self):
        assert linear_interpolate(0.0, 2.0, 10.0, 12.0, 0.0) == pytest.approx(2.0)

    def test_extrapolation(self):
        result = linear_interpolate(0.0, 0.0, 10.0, 10.0, 15.0)
        assert result == pytest.approx(15.0)


class TestMovingAverage:
    def test_simple_case(self):
        result = moving_average([1.0, 2.0, 3.0, 4.0, 5.0], 3)
        assert result[2] == pytest.approx(2.0)
        assert result[-1] == pytest.approx(4.0)

    def test_window_one(self):
        vals = [3.0, 1.0, 4.0]
        assert moving_average(vals, 1) == pytest.approx(vals)


class TestIsClose:
    def test_equal_values(self):
        assert is_close(1.0, 1.0) is True

    def test_slightly_different(self):
        assert is_close(1.0, 1.0 + 1e-10) is True

    def test_clearly_different(self):
        assert is_close(1.0, 2.0) is False


class TestGeometricMean:
    def test_two_values(self):
        assert geometric_mean([4.0, 9.0]) == pytest.approx(6.0)

    def test_single_value(self):
        assert geometric_mean([5.0]) == pytest.approx(5.0)

    def test_all_ones(self):
        assert geometric_mean([1.0, 1.0, 1.0]) == pytest.approx(1.0)


class TestHarmonicMean:
    def test_two_values(self):
        assert harmonic_mean([2.0, 3.0]) == pytest.approx(2.4)

    def test_equal_values(self):
        assert harmonic_mean([4.0, 4.0]) == pytest.approx(4.0)


class TestNormalize:
    def test_range_zero_to_one(self):
        result = normalize([0.0, 5.0, 10.0])
        assert result[0] == pytest.approx(0.0)
        assert result[-1] == pytest.approx(1.0)
        assert result[1] == pytest.approx(0.5)

    def test_custom_range(self):
        result = normalize([0.0, 10.0], low=0.0, high=100.0)
        assert result[0] == pytest.approx(0.0)
        assert result[-1] == pytest.approx(100.0)


class TestSafeSqrt:
    def test_positive(self):
        assert safe_sqrt(9.0) == pytest.approx(3.0)

    def test_zero(self):
        assert safe_sqrt(0.0) == pytest.approx(0.0)


class TestLogBase:
    def test_base_10(self):
        assert log_base(100.0, 10.0) == pytest.approx(2.0)

    def test_base_2(self):
        assert log_base(8.0, 2.0) == pytest.approx(3.0)


class TestVariance:
    def test_population(self):
        assert variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(4.0)

    def test_constant_series(self):
        assert variance([5.0, 5.0, 5.0]) == pytest.approx(0.0)


class TestStddev:
    def test_population(self):
        assert stddev([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) == pytest.approx(2.0)


class TestWeightedAverage:
    def test_equal_weights(self):
        assert weighted_average([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) == pytest.approx(2.0)

    def test_skewed_weights(self):
        assert weighted_average([0.0, 10.0], [1.0, 3.0]) == pytest.approx(7.5)
