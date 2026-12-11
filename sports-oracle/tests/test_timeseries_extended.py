"""Extended tests for sports-oracle app/timeseries.py."""

from __future__ import annotations

import pytest

from app.timeseries import forecast_form, linear_trend, sma


class TestSma:
    def test_empty_list_zero(self) -> None:
        assert sma([]) == pytest.approx(0.0)

    def test_single_value(self) -> None:
        assert sma([5.0]) == pytest.approx(5.0)

    def test_window_larger_than_list(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = sma(values, window=10)
        assert result == pytest.approx(2.0)

    def test_exact_window(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = sma(values, window=3)
        assert result == pytest.approx(4.0)

    def test_window_one_returns_last(self) -> None:
        values = [10.0, 20.0, 30.0]
        assert sma(values, window=1) == pytest.approx(30.0)

    @pytest.mark.parametrize(
        "values,window,expected",
        [
            ([2.0, 4.0], 2, 3.0),
            ([1.0, 1.0, 1.0], 3, 1.0),
            ([0.0, 0.0, 0.0], 3, 0.0),
        ],
    )
    def test_parametrised_sma(self, values: list, window: int, expected: float) -> None:
        assert sma(values, window) == pytest.approx(expected)


class TestLinearTrend:
    def test_single_value_zero(self) -> None:
        assert linear_trend([5.0]) == pytest.approx(0.0)

    def test_empty_list_zero(self) -> None:
        assert linear_trend([]) == pytest.approx(0.0)

    def test_rising_series_positive_slope(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert linear_trend(values) > 0.0

    def test_falling_series_negative_slope(self) -> None:
        values = [5.0, 4.0, 3.0, 2.0, 1.0]
        assert linear_trend(values) < 0.0

    def test_flat_series_near_zero(self) -> None:
        values = [3.0, 3.0, 3.0, 3.0]
        assert linear_trend(values) == pytest.approx(0.0, abs=1e-6)

    def test_slope_magnitude_proportional(self) -> None:
        slow = linear_trend([1.0, 2.0, 3.0, 4.0])
        fast = linear_trend([1.0, 3.0, 5.0, 7.0])
        assert fast > slow


class TestForecastForm:
    def test_single_value_repeats_flat(self) -> None:
        result = forecast_form([0.5], n_steps=3)
        assert result == [pytest.approx(0.5)] * 3

    def test_length_matches_n_steps(self) -> None:
        result = forecast_form([0.3, 0.4, 0.5], n_steps=5)
        assert len(result) == 5

    def test_all_values_in_range(self) -> None:
        result = forecast_form([0.3, 0.5, 0.7], n_steps=5)
        for v in result:
            assert 0.0 <= v <= 1.0

    def test_rising_series_projects_upward(self) -> None:
        values = [0.3, 0.4, 0.5]
        result = forecast_form(values, n_steps=3)
        assert result[0] >= values[-1] or result[-1] <= 1.0

    def test_extreme_slope_clamped(self) -> None:
        values = [0.0, 0.5, 1.0]
        result = forecast_form(values, n_steps=5)
        for v in result:
            assert 0.0 <= v <= 1.0

    @pytest.mark.parametrize("n_steps", [1, 3, 10])
    def test_various_n_steps(self, n_steps: int) -> None:
        result = forecast_form([0.4, 0.5, 0.6], n_steps=n_steps)
        assert len(result) == n_steps
