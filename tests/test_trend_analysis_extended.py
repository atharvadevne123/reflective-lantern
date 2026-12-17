"""Extended tests for app.trend_analysis."""
from __future__ import annotations

import pytest

from app.trend_analysis import (
    autocorrelation,
    cumulative_sum,
    detect_change_points,
    exponential_weighted_mean,
    linear_trend,
    normalised_range,
    peak_valley_count,
    percentage_change,
    rate_of_change,
    rolling_mean,
    trend_strength,
    year_over_year_growth,
)


class TestLinearTrend:
    def test_upward_trend(self):
        result = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result.slope > 0.0

    def test_flat(self):
        result = linear_trend([3.0, 3.0, 3.0, 3.0])
        assert abs(result.slope) < 1e-10

    def test_downward(self):
        result = linear_trend([5.0, 4.0, 3.0, 2.0, 1.0])
        assert result.slope < 0.0


class TestPercentageChange:
    def test_increase(self):
        assert percentage_change(100.0, 110.0) == pytest.approx(10.0)

    def test_decrease(self):
        assert percentage_change(100.0, 90.0) == pytest.approx(-10.0)

    def test_zero_old(self):
        assert percentage_change(0.0, 50.0) == 0.0


class TestRollingMean:
    def test_window_3(self):
        result = rolling_mean([1.0, 2.0, 3.0, 4.0, 5.0], 3)
        assert len(result) > 0
        assert all(isinstance(v, float) for v in result)

    def test_window_1_identity(self):
        vals = [2.0, 4.0, 6.0]
        result = rolling_mean(vals, 1)
        assert result == pytest.approx(vals)


class TestDetectChangePoints:
    def test_step_change(self):
        vals = [1.0] * 10 + [100.0] * 10
        cps = detect_change_points(vals)
        assert len(cps) >= 1

    def test_flat_no_change_points(self):
        vals = [5.0] * 20
        cps = detect_change_points(vals)
        assert len(cps) == 0


class TestYearOverYearGrowth:
    def test_flat_zero_growth(self):
        monthly = [100.0] * 24
        growth = year_over_year_growth(monthly)
        assert all(abs(g) < 1e-9 for g in growth)

    def test_length(self):
        monthly = list(range(1, 25))
        growth = year_over_year_growth(monthly)
        assert len(growth) == 12


class TestRateOfChange:
    def test_equal_steps(self):
        vals = [2.0, 4.0, 8.0]
        roc = rate_of_change(vals)
        assert roc[0] == pytest.approx(100.0)
        assert roc[1] == pytest.approx(100.0)

    def test_lag_2(self):
        vals = [0.0, 1.0, 2.0, 4.0, 6.0]
        roc = rate_of_change(vals, lag=2)
        assert len(roc) == len(vals) - 2


class TestCumulativeSum:
    def test_basic(self):
        result = cumulative_sum([1.0, 2.0, 3.0])
        assert result[-1] == pytest.approx(6.0)
        assert result[0] == pytest.approx(1.0)

    def test_empty(self):
        assert cumulative_sum([]) == []


class TestExponentialWeightedMean:
    def test_length_preserved(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = exponential_weighted_mean(vals)
        assert len(result) == len(vals)

    def test_last_value_close_to_last_input(self):
        vals = [1.0] * 50 + [10.0]
        result = exponential_weighted_mean(vals, alpha=0.9)
        assert result[-1] > 5.0


class TestTrendStrength:
    def test_strong_trend(self):
        vals = list(range(1, 21))
        strength = trend_strength([float(v) for v in vals])
        assert 0.0 <= strength <= 1.0

    def test_flat_returns_float(self):
        vals = [5.0] * 20
        strength = trend_strength(vals)
        assert isinstance(strength, float)


class TestPeakValleyCount:
    def test_zigzag(self):
        vals = [1.0, 3.0, 1.0, 3.0, 1.0]
        result = peak_valley_count(vals)
        assert result["peaks"] >= 1
        assert result["valleys"] >= 1

    def test_flat_zero_count(self):
        vals = [5.0] * 10
        result = peak_valley_count(vals)
        assert result["peaks"] == 0
        assert result["valleys"] == 0


class TestNormalisedRange:
    def test_zero_to_ten(self):
        assert normalised_range([0.0, 5.0, 10.0]) == pytest.approx(10.0)

    def test_constant(self):
        assert normalised_range([3.0, 3.0, 3.0]) == pytest.approx(0.0)

    def test_raises_on_zero_mean(self):
        with pytest.raises(ValueError):
            normalised_range([-5.0, 5.0])


class TestAutocorrelation:
    def test_lag_0_is_one(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert autocorrelation(vals, lag=0) == pytest.approx(1.0)

    def test_perfectly_periodic(self):
        vals = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        ac = autocorrelation(vals, lag=2)
        assert ac > 0.5
