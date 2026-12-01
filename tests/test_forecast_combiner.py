"""Tests for the forecast_combiner module."""

from __future__ import annotations

import pytest

from app.forecast_combiner import (
    ForecastSource,
    combine_forecasts,
    median_ensemble,
    trim_outlier_forecasts,
    weighted_average_forecast,
)

# ---------------------------------------------------------------------------
# ForecastSource
# ---------------------------------------------------------------------------


def test_forecast_source_creation() -> None:
    fs = ForecastSource("model_a", [1.0, 2.0, 3.0])
    assert fs.name == "model_a"
    assert len(fs.values) == 3


def test_forecast_source_negative_weight_raises() -> None:
    with pytest.raises(ValueError):
        ForecastSource("m", [1.0], weight=-0.1)


def test_forecast_source_empty_values_raises() -> None:
    with pytest.raises(ValueError):
        ForecastSource("m", [])


def test_forecast_source_to_dict_keys() -> None:
    fs = ForecastSource("m", [1.0, 2.0])
    d = fs.to_dict()
    assert set(d.keys()) == {"name", "weight", "length"}


# ---------------------------------------------------------------------------
# combine_forecasts
# ---------------------------------------------------------------------------


def test_combine_mean_basic() -> None:
    sources = [
        ForecastSource("a", [1.0, 2.0, 3.0]),
        ForecastSource("b", [3.0, 4.0, 5.0]),
    ]
    result = combine_forecasts(sources, strategy="mean")
    assert result == pytest.approx([2.0, 3.0, 4.0])


def test_combine_median_basic() -> None:
    sources = [
        ForecastSource("a", [1.0, 2.0]),
        ForecastSource("b", [3.0, 4.0]),
        ForecastSource("c", [5.0, 6.0]),
    ]
    result = combine_forecasts(sources, strategy="median")
    assert result == pytest.approx([3.0, 4.0])


def test_combine_weighted_basic() -> None:
    sources = [
        ForecastSource("a", [0.0, 0.0], weight=1.0),
        ForecastSource("b", [4.0, 4.0], weight=3.0),
    ]
    result = combine_forecasts(sources, strategy="weighted")
    assert result == pytest.approx([3.0, 3.0])


def test_combine_empty_returns_empty() -> None:
    assert combine_forecasts([]) == []


def test_combine_mismatched_lengths_raises() -> None:
    sources = [
        ForecastSource("a", [1.0, 2.0]),
        ForecastSource("b", [1.0]),
    ]
    with pytest.raises(ValueError):
        combine_forecasts(sources)


def test_combine_unknown_strategy_raises() -> None:
    sources = [ForecastSource("a", [1.0, 2.0])]
    with pytest.raises(ValueError, match="Unknown combination strategy"):
        combine_forecasts(sources, strategy="random")


# ---------------------------------------------------------------------------
# weighted_average_forecast
# ---------------------------------------------------------------------------


def test_weighted_average_equal_weights() -> None:
    sources = [
        ForecastSource("a", [2.0, 4.0]),
        ForecastSource("b", [4.0, 8.0]),
    ]
    result = weighted_average_forecast(sources)
    assert result == pytest.approx([3.0, 6.0])


def test_weighted_average_zero_total_weight_raises() -> None:
    sources = [ForecastSource("a", [1.0], weight=0.0)]
    with pytest.raises(ValueError):
        weighted_average_forecast(sources)


def test_weighted_average_empty_returns_empty() -> None:
    assert weighted_average_forecast([]) == []


# ---------------------------------------------------------------------------
# median_ensemble
# ---------------------------------------------------------------------------


def test_median_ensemble_odd_sources() -> None:
    result = median_ensemble([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
    assert result == pytest.approx([3.0, 3.0])


def test_median_ensemble_two_sources() -> None:
    result = median_ensemble([[1.0, 2.0], [3.0, 4.0]])
    assert result == pytest.approx([2.0, 3.0])


def test_median_ensemble_empty_returns_empty() -> None:
    assert median_ensemble([]) == []


def test_median_ensemble_mismatched_raises() -> None:
    with pytest.raises(ValueError):
        median_ensemble([[1.0, 2.0], [3.0]])


# ---------------------------------------------------------------------------
# trim_outlier_forecasts
# ---------------------------------------------------------------------------


def test_trim_outlier_keeps_majority() -> None:
    sources = [
        ForecastSource("low", [1.0] * 10),
        ForecastSource("mid", [5.0] * 10),
        ForecastSource("high", [100.0] * 10),
    ]
    trimmed = trim_outlier_forecasts(sources, lower_pct=10.0, upper_pct=90.0)
    assert len(trimmed) >= 1


def test_trim_outlier_empty_returns_empty() -> None:
    assert trim_outlier_forecasts([]) == []


@pytest.mark.parametrize("strategy", ["mean", "median", "weighted"])
def test_combine_all_strategies_return_correct_length(strategy: str) -> None:
    sources = [
        ForecastSource("a", [1.0, 2.0, 3.0, 4.0, 5.0]),
        ForecastSource("b", [5.0, 4.0, 3.0, 2.0, 1.0]),
    ]
    result = combine_forecasts(sources, strategy=strategy)
    assert len(result) == 5


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_forecast_source_to_dict_matches_exactly() -> None:
    fs = ForecastSource("model_a", [1.0, 2.0, 3.0], weight=0.5)
    d = fs.to_dict()
    assert d == {"name": "model_a", "weight": 0.5, "length": 3}


def test_median_ensemble_three_series() -> None:
    series = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    result = median_ensemble(series)
    assert result == pytest.approx([3.0, 4.0])


def test_combine_forecasts_unknown_strategy_error_message() -> None:
    sources = [ForecastSource("a", [1.0])]
    with pytest.raises(ValueError, match="Unknown combination strategy"):
        combine_forecasts(sources, strategy="unknown")


def test_weighted_average_all_zero_weight_raises() -> None:
    sources = [ForecastSource("a", [1.0], weight=0.0)]
    with pytest.raises(ValueError, match="Total weight must be non-zero"):
        weighted_average_forecast(sources)
