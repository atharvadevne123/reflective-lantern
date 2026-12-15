"""Time-series forecasting tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.time_series import (
    anomaly_scores_zscore,
    compute_rolling_average,
    forecast_next_n,
    linear_trend,
    summarise_trend,
)


def test_rolling_average_basic():
    result = compute_rolling_average([1.0, 2.0, 3.0, 4.0], window=2)
    assert result[0] is None
    assert result[1] == pytest.approx(1.5)
    assert result[2] == pytest.approx(2.5)


def test_rolling_average_first_elements_none():
    result = compute_rolling_average([10, 20, 30, 40], window=3)
    assert result[0] is None
    assert result[1] is None
    assert result[2] is not None


def test_rolling_average_window_one():
    values = [5.0, 10.0, 15.0]
    result = compute_rolling_average(values, window=1)
    assert result == values


def test_linear_trend_increasing():
    trend = linear_trend([1.0, 2.0, 3.0, 4.0, 5.0])
    assert trend["slope"] == pytest.approx(1.0, abs=0.01)


def test_linear_trend_constant():
    trend = linear_trend([5.0, 5.0, 5.0, 5.0])
    assert abs(trend["slope"]) < 0.01


def test_linear_trend_too_few_values():
    with pytest.raises(ValueError):
        linear_trend([3.0])


def test_forecast_returns_n_values():
    forecasts = forecast_next_n([1.0, 2.0, 3.0], n=4)
    assert len(forecasts) == 4


def test_forecast_continues_linear_trend():
    forecasts = forecast_next_n([1.0, 2.0, 3.0, 4.0, 5.0], n=2)
    assert forecasts[0] == pytest.approx(6.0, abs=0.1)
    assert forecasts[1] == pytest.approx(7.0, abs=0.1)


def test_anomaly_scores_constant():
    scores = anomaly_scores_zscore([5.0, 5.0, 5.0, 5.0])
    assert all(s == 0.0 for s in scores)


def test_anomaly_scores_outlier_has_high_z():
    values = [5.0, 5.0, 5.0, 100.0]
    scores = anomaly_scores_zscore(values)
    assert abs(scores[-1]) > 1.5


@pytest.mark.parametrize(
    "values,expected_direction",
    [
        ([1, 2, 3, 4, 5], "increasing"),
        ([5, 4, 3, 2, 1], "decreasing"),
        ([3, 3, 3, 3, 3], "stable"),
    ],
)
def test_summarise_trend_direction(values, expected_direction):
    summary = summarise_trend(values)
    assert summary["direction"] == expected_direction


def test_summarise_trend_empty():
    assert summarise_trend([]) == {}


def test_summarise_trend_has_forecast():
    summary = summarise_trend([1.0, 2.0, 3.0])
    assert "forecast_4" in summary
    assert len(summary["forecast_4"]) == 4
