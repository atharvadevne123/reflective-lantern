"""Extended tests for app/time_series.py – load_factor, peak_to_valley_ratio, autocorrelation."""

from __future__ import annotations

import pytest

from app.time_series import (
    autocorrelation,
    load_factor,
    peak_to_valley_ratio,
    simple_moving_average,
)


class TestLoadFactor:
    def test_flat_series_is_one(self) -> None:
        assert load_factor([10.0, 10.0, 10.0]) == pytest.approx(1.0)

    def test_empty_is_zero(self) -> None:
        assert load_factor([]) == pytest.approx(0.0)

    def test_all_zero_is_zero(self) -> None:
        assert load_factor([0.0, 0.0]) == pytest.approx(0.0)

    def test_half_load(self) -> None:
        # mean=5, peak=10 → LF=0.5
        assert load_factor([10.0, 0.0]) == pytest.approx(0.5)

    def test_single_value(self) -> None:
        assert load_factor([7.0]) == pytest.approx(1.0)

    def test_bounded_above_one(self) -> None:
        result = load_factor([1.0, 5.0, 3.0, 2.0])
        assert 0.0 <= result <= 1.0

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([4.0, 4.0, 4.0, 4.0], 1.0),
            ([10.0, 0.0, 0.0, 0.0], 0.25),
        ],
    )
    def test_parametrized(self, values: list[float], expected: float) -> None:
        assert load_factor(values) == pytest.approx(expected)


class TestPeakToValleyRatio:
    def test_empty_returns_zero(self) -> None:
        assert peak_to_valley_ratio([]) == pytest.approx(0.0)

    def test_all_same_returns_one(self) -> None:
        assert peak_to_valley_ratio([5.0, 5.0, 5.0]) == pytest.approx(1.0)

    def test_zero_minimum_returns_zero(self) -> None:
        assert peak_to_valley_ratio([0.0, 10.0]) == pytest.approx(0.0)

    def test_basic_ratio(self) -> None:
        assert peak_to_valley_ratio([2.0, 10.0]) == pytest.approx(5.0)

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([1.0, 4.0], 4.0),
            ([3.0, 3.0, 3.0], 1.0),
        ],
    )
    def test_parametrized(self, values: list[float], expected: float) -> None:
        assert peak_to_valley_ratio(values) == pytest.approx(expected)


class TestAutocorrelation:
    def test_perfectly_correlated_series(self) -> None:
        # Constant series has undefined correlation, function returns 0
        result = autocorrelation([5.0, 5.0, 5.0, 5.0], lag=1)
        assert result == pytest.approx(0.0)

    def test_perfectly_periodic_series(self) -> None:
        # [1, 0, 1, 0, 1, 0] at lag=2 should have high positive autocorrelation
        series = [1.0, 0.0] * 10
        result = autocorrelation(series, lag=2)
        assert result > 0.5

    def test_empty_series_raises(self) -> None:
        with pytest.raises(ValueError):
            autocorrelation([], lag=1)

    def test_lag_zero_raises(self) -> None:
        with pytest.raises(ValueError):
            autocorrelation([1.0, 2.0, 3.0], lag=0)

    def test_result_bounded(self) -> None:
        series = [float(i) for i in range(20)]
        result = autocorrelation(series, lag=1)
        assert -1.0 <= result <= 1.0


class TestSimpleMovingAverageExtended:
    def test_window_1_is_identity(self) -> None:
        values = [1.0, 2.0, 3.0]
        assert simple_moving_average(values, window=1) == pytest.approx(values)

    def test_window_equals_length(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = simple_moving_average(values, window=3)
        assert len(result) == len(values)

    def test_smoothing_reduces_range(self) -> None:
        values = [0.0, 10.0, 0.0, 10.0, 0.0]
        result = simple_moving_average(values, window=3)
        assert max(result) <= max(values)

    def test_monotone_series_preserved(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = simple_moving_average(values, window=3)
        for i in range(len(result) - 1):
            assert result[i] <= result[i + 1]
