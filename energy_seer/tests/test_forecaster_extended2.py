"""Extended tests for energy_seer forecaster module."""

from __future__ import annotations

import pytest

from app.forecaster import (
    forecast_horizon_accuracy,
    linear_trend,
    moving_average_forecast,
    seasonal_decompose_simple,
)


class TestLinearTrend:
    def test_empty_returns_zeros(self):
        result = linear_trend([])
        assert result == {"slope": 0.0, "intercept": 0.0, "next": 0.0}

    def test_single_value(self):
        result = linear_trend([5.0])
        assert result["intercept"] == pytest.approx(5.0)
        assert result["slope"] == pytest.approx(0.0)

    def test_flat_series_zero_slope(self):
        result = linear_trend([3.0, 3.0, 3.0, 3.0])
        assert result["slope"] == pytest.approx(0.0, abs=1e-6)

    def test_rising_series_positive_slope(self):
        result = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result["slope"] > 0

    def test_falling_series_negative_slope(self):
        result = linear_trend([5.0, 4.0, 3.0, 2.0, 1.0])
        assert result["slope"] < 0

    def test_has_all_keys(self):
        result = linear_trend([1.0, 2.0, 3.0])
        assert set(result.keys()) == {"slope", "intercept", "next"}

    def test_next_extrapolates_trend(self):
        result = linear_trend([0.0, 1.0, 2.0, 3.0])
        assert result["next"] == pytest.approx(4.0, abs=0.1)

    @pytest.mark.parametrize("n", [2, 5, 10])
    def test_various_lengths(self, n):
        values = list(range(n))
        result = linear_trend([float(v) for v in values])
        assert isinstance(result["slope"], float)


class TestSeasonalDecomposeSimple:
    def test_too_short_returns_empty(self):
        result = seasonal_decompose_simple([1.0, 2.0], period=24)
        assert result["seasonal"] == []
        assert result["trend"] == []
        assert result["residual"] == []

    def test_has_all_keys(self):
        result = seasonal_decompose_simple(list(range(48)), period=24)
        assert set(result.keys()) == {"seasonal", "trend", "residual"}

    def test_seasonal_length_equals_period(self):
        result = seasonal_decompose_simple([float(i % 24) for i in range(96)], period=24)
        assert len(result["seasonal"]) == 24

    def test_trend_length_equals_input(self):
        values = [float(i) for i in range(48)]
        result = seasonal_decompose_simple(values, period=24)
        assert len(result["trend"]) == 48

    def test_residual_length_equals_input(self):
        values = [float(i % 24) for i in range(96)]
        result = seasonal_decompose_simple(values, period=24)
        assert len(result["residual"]) == 96


class TestMovingAverageForecast:
    def test_single_step_returns_one(self):
        result = moving_average_forecast([1.0, 2.0, 3.0], steps=1)
        assert len(result) == 1

    def test_multiple_steps(self):
        result = moving_average_forecast([1.0, 2.0, 3.0], steps=3)
        assert len(result) == 3

    def test_flat_series_forecast_equals_value(self):
        result = moving_average_forecast([5.0] * 10, window=5, steps=1)
        assert result[0] == pytest.approx(5.0)

    def test_window_larger_than_series(self):
        result = moving_average_forecast([1.0, 2.0], window=100, steps=1)
        assert result[0] == pytest.approx(1.5)

    @pytest.mark.parametrize("steps", [1, 2, 5])
    def test_various_steps(self, steps):
        result = moving_average_forecast([float(i) for i in range(10)], steps=steps)
        assert len(result) == steps


class TestForecastHorizonAccuracy:
    def test_empty_returns_zeros(self):
        result = forecast_horizon_accuracy([], [], horizon=24)
        assert result == {"mae": 0.0, "rmse": 0.0, "n_evaluated": 0}

    def test_perfect_forecast_zero_error(self):
        actual = [1.0, 2.0, 3.0, 4.0]
        result = forecast_horizon_accuracy(actual, actual, horizon=4)
        assert result["mae"] == pytest.approx(0.0)
        assert result["rmse"] == pytest.approx(0.0)

    def test_has_expected_keys(self):
        actual = [1.0, 2.0, 3.0]
        result = forecast_horizon_accuracy(actual, actual, horizon=3)
        assert set(result.keys()) == {"mae", "rmse", "n_evaluated"}

    def test_n_evaluated_limited_by_horizon(self):
        actual = [1.0] * 10
        result = forecast_horizon_accuracy(actual, actual, horizon=5)
        assert result["n_evaluated"] == 5

    def test_mae_nonnegative(self):
        actual = [1.0, 2.0, 3.0]
        predicted = [1.5, 2.5, 3.5]
        result = forecast_horizon_accuracy(actual, predicted, horizon=3)
        assert result["mae"] >= 0.0

    def test_rmse_gte_mae(self):
        actual = [1.0, 2.0, 5.0]
        predicted = [1.0, 2.0, 2.0]
        result = forecast_horizon_accuracy(actual, predicted, horizon=3)
        assert result["rmse"] >= result["mae"]
