"""Extended tests for forecasting module."""

from __future__ import annotations

import pytest

from app.forecasting import (
    bias_score,
    confidence_interval,
    consecutive_miss_count,
    directional_accuracy,
    drift_forecast,
    ensemble_forecast,
    exponential_smoothing_forecast,
    forecast_bias,
    forecast_coverage,
    forecast_direction,
    forecast_residuals,
    forecast_summary,
    forecast_volatility,
    horizon_degradation,
    mae_score,
    mape_score,
    naive_forecast,
    peak_forecast_hour,
    quantile_forecast,
    rmse_score,
    seasonal_naive_forecast,
    stepwise_error_growth,
    weighted_ensemble_forecast,
    weighted_forecast,
)


def test_naive_forecast_basic() -> None:
    result = naive_forecast(5.0, 3)
    assert result == [5.0, 5.0, 5.0]


def test_naive_forecast_zero_steps() -> None:
    assert naive_forecast(10.0, 0) == []
    assert naive_forecast(10.0, -1) == []


def test_drift_forecast_single_value() -> None:
    result = drift_forecast([7.0], 3)
    assert result == [7.0, 7.0, 7.0]


def test_drift_forecast_upward() -> None:
    result = drift_forecast([1.0, 2.0, 3.0], 2)
    assert result == [4.0, 5.0]


def test_seasonal_naive_forecast_period() -> None:
    values = list(range(24))
    result = seasonal_naive_forecast(values, 2, period=24)
    assert len(result) == 2


def test_exponential_smoothing_alpha_error() -> None:
    with pytest.raises(ValueError):
        exponential_smoothing_forecast([1.0, 2.0], 2, alpha=0.0)
    with pytest.raises(ValueError):
        exponential_smoothing_forecast([1.0, 2.0], 2, alpha=1.5)


def test_exponential_smoothing_basic() -> None:
    result = exponential_smoothing_forecast([1.0, 2.0, 3.0], 2, alpha=1.0)
    assert len(result) == 2
    assert all(v == result[0] for v in result)


def test_forecast_summary_empty() -> None:
    s = forecast_summary([])
    assert s["steps"] == 0
    assert s["total"] == 0.0


def test_forecast_summary_values() -> None:
    s = forecast_summary([2.0, 4.0, 6.0])
    assert s["mean"] == 4.0
    assert s["min"] == 2.0
    assert s["max"] == 6.0
    assert s["total"] == 12.0


def test_ensemble_forecast_empty() -> None:
    assert ensemble_forecast([], 3) == []
    assert ensemble_forecast([1.0], 0) == []


def test_ensemble_forecast_basic() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
    result = ensemble_forecast(values, 3)
    assert len(result) == 3


def test_forecast_bias_mismatch() -> None:
    with pytest.raises(ValueError):
        forecast_bias([1.0, 2.0], [1.0])


def test_forecast_bias_zero() -> None:
    assert forecast_bias([1.0, 2.0], [1.0, 2.0]) == 0.0


def test_mae_score_basic() -> None:
    assert mae_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_mae_score_error() -> None:
    with pytest.raises(ValueError):
        mae_score([], [])


def test_rmse_score_perfect() -> None:
    assert rmse_score([1.0, 2.0], [1.0, 2.0]) == 0.0


def test_mape_score_zero_actual_skipped() -> None:
    result = mape_score([0.0, 0.0], [1.0, 2.0])
    assert result == 0.0


def test_forecast_residuals_basic() -> None:
    result = forecast_residuals([3.0, 5.0], [1.0, 2.0])
    assert result == [2.0, 3.0]


def test_weighted_forecast_basic() -> None:
    result = weighted_forecast([10.0, 20.0], [1.0, 1.0])
    assert result == 15.0


def test_weighted_forecast_zero_weights() -> None:
    with pytest.raises(ValueError):
        weighted_forecast([1.0], [0.0])


def test_bias_score_basic() -> None:
    assert bias_score([2.0, 4.0], [3.0, 5.0]) == 1.0


def test_forecast_direction_up() -> None:
    assert forecast_direction([110.0, 120.0], 100.0) == "up"


def test_forecast_direction_down() -> None:
    assert forecast_direction([80.0, 85.0], 100.0) == "down"


def test_forecast_direction_flat() -> None:
    assert forecast_direction([100.0, 100.5], 100.0) == "flat"


def test_forecast_coverage_full() -> None:
    result = forecast_coverage([5.0, 10.0], [4.0, 9.0], [6.0, 11.0])
    assert result == 1.0


def test_forecast_coverage_none() -> None:
    result = forecast_coverage([5.0, 10.0], [6.0, 11.0], [7.0, 12.0])
    assert result == 0.0


def test_confidence_interval_basic() -> None:
    result = confidence_interval([10.0, 20.0], std_error=1.0, z_score=2.0)
    assert len(result) == 2
    assert result[0]["lower"] < result[0]["point"] < result[0]["upper"]


def test_stepwise_error_growth_basic() -> None:
    result = stepwise_error_growth([1.0, 2.0, 3.0], base_error=1.0, growth_factor=2.0)
    assert result[0] == 1.0
    assert result[1] == 2.0
    assert result[2] == 4.0


def test_weighted_ensemble_forecast_equal_weights() -> None:
    result = weighted_ensemble_forecast([[2.0, 4.0], [4.0, 6.0]])
    assert result == [3.0, 5.0]


def test_weighted_ensemble_forecast_mismatch() -> None:
    with pytest.raises(ValueError):
        weighted_ensemble_forecast([[1.0, 2.0], [3.0]])


def test_consecutive_miss_count_basic() -> None:
    actual = [1.0, 1.0, 1.0, 1.0]
    predicted = [2.0, 2.0, 1.0, 2.0]
    assert consecutive_miss_count(actual, predicted, threshold=0.5) == 2


def test_horizon_degradation_slope() -> None:
    errors = [1.0, 2.0, 3.0, 4.0]
    slope = horizon_degradation(errors)
    assert isinstance(slope, float)
    assert slope > 0


def test_horizon_degradation_projected() -> None:
    result = horizon_degradation([1.0, 2.0, 3.0], horizon=4)
    assert len(result) == 4


def test_quantile_forecast_basic() -> None:
    history = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = quantile_forecast(history, steps=3)
    assert "q10" in result
    assert "q50" in result
    assert "q90" in result


def test_quantile_forecast_invalid_steps() -> None:
    with pytest.raises(ValueError):
        quantile_forecast([1.0, 2.0], steps=0)


def test_peak_forecast_hour_basic() -> None:
    forecasts = [1.0, 5.0, 3.0, 2.0]
    assert peak_forecast_hour(forecasts) == 1


def test_forecast_volatility_zero_mean() -> None:
    assert forecast_volatility([0.0, 0.0]) == 0.0


def test_forecast_volatility_basic() -> None:
    result = forecast_volatility([1.0, 2.0, 3.0])
    assert result >= 0.0


def test_directional_accuracy_perfect() -> None:
    actual = [1.0, 2.0, 3.0, 4.0]
    predicted = [1.0, 2.1, 3.1, 4.1]
    assert directional_accuracy(actual, predicted) == 1.0
