"""Extended tests for ticket-oracle volume forecaster."""

from __future__ import annotations

import pytest

from app.forecaster import (
    compute_sma,
    fit_linear_trend,
    forecast_volume,
)


class TestComputeSma:
    def test_window_1_returns_original(self):
        values = [1.0, 2.0, 3.0, 4.0]
        result = compute_sma(values, window=1)
        assert result == pytest.approx(values)

    def test_window_equals_length(self):
        values = [2.0, 4.0, 6.0]
        result = compute_sma(values, window=3)
        assert result == pytest.approx([4.0])

    def test_window_2_on_4_values(self):
        values = [1.0, 2.0, 3.0, 4.0]
        result = compute_sma(values, window=2)
        assert len(result) == 3
        assert result[0] == pytest.approx(1.5)

    def test_window_exceeds_length_raises(self):
        with pytest.raises(ValueError):
            compute_sma([1.0, 2.0], window=5)

    def test_zero_window_raises(self):
        with pytest.raises(ValueError):
            compute_sma([1.0, 2.0, 3.0], window=0)

    def test_flat_series_sma_equals_value(self):
        values = [5.0] * 10
        result = compute_sma(values, window=4)
        assert all(v == pytest.approx(5.0) for v in result)

    @pytest.mark.parametrize("window", [1, 2, 3])
    def test_output_length(self, window):
        values = [float(i) for i in range(5)]
        result = compute_sma(values, window=window)
        assert len(result) == 5 - window + 1


class TestFitLinearTrend:
    def test_returns_tuple(self):
        result = fit_linear_trend([1.0, 2.0, 3.0])
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_rising_series_positive_slope(self):
        slope, _ = fit_linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
        assert slope > 0

    def test_falling_series_negative_slope(self):
        slope, _ = fit_linear_trend([5.0, 4.0, 3.0, 2.0, 1.0])
        assert slope < 0

    def test_flat_series_zero_slope(self):
        slope, _ = fit_linear_trend([3.0, 3.0, 3.0, 3.0])
        assert slope == pytest.approx(0.0, abs=1e-6)

    def test_single_value_zero_slope(self):
        slope, intercept = fit_linear_trend([7.0])
        assert slope == pytest.approx(0.0)
        assert intercept == pytest.approx(7.0)

    def test_empty_zero_slope(self):
        slope, intercept = fit_linear_trend([])
        assert slope == pytest.approx(0.0)
        assert intercept == pytest.approx(0.0)


class TestForecastVolume:
    def test_insufficient_data_returns_dict(self):
        result = forecast_volume([10.0, 20.0, 15.0])
        assert result["trend"] == "insufficient_data"

    def test_has_expected_keys(self):
        result = forecast_volume([10.0, 15.0, 12.0, 14.0, 13.0], horizon_hours=24)
        assert "forecast" in result
        assert "trend" in result
        assert "slope" in result

    def test_forecast_length_equals_horizon(self):
        result = forecast_volume([10.0, 15.0, 12.0, 14.0, 13.0, 11.0], horizon_hours=12)
        assert len(result["forecast"]) == 12

    def test_forecast_nonnegative(self):
        result = forecast_volume([1.0] * 10, horizon_hours=6)
        assert all(v >= 0.0 for v in result["forecast"])

    def test_increasing_trend_label(self):
        values = [1.0, 10.0, 20.0, 30.0, 40.0, 50.0]
        result = forecast_volume(values, horizon_hours=5)
        assert result["trend"] == "increasing"

    def test_stable_trend_label(self):
        values = [10.0, 10.1, 9.9, 10.05, 10.0, 9.95]
        result = forecast_volume(values, horizon_hours=5)
        assert result["trend"] == "stable"

    def test_empty_history(self):
        result = forecast_volume([], horizon_hours=5)
        assert result["trend"] == "insufficient_data"
        assert result["forecast"] == []

    @pytest.mark.parametrize("horizon", [1, 6, 24, 48])
    def test_various_horizons(self, horizon):
        values = [float(i) for i in range(10)]
        result = forecast_volume(values, horizon_hours=horizon)
        assert len(result["forecast"]) == horizon
