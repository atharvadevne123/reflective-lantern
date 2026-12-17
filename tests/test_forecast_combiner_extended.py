"""Extended tests for app.forecast_combiner – ensemble strategies and edge cases."""

from __future__ import annotations

import pytest

from app.forecast_combiner import (
    ForecastSource,
    combine_forecasts,
    median_ensemble,
    trim_outlier_forecasts,
    weighted_average_forecast,
)


def _src(name: str, values: list[float], weight: float = 1.0) -> ForecastSource:
    return ForecastSource(name=name, values=values, weight=weight)


class TestCombineForecasts:
    def test_mean_strategy_average(self) -> None:
        sources = [_src("a", [10.0, 20.0]), _src("b", [20.0, 30.0])]
        result = combine_forecasts(sources, strategy="mean")
        assert result[0] == pytest.approx(15.0)
        assert result[1] == pytest.approx(25.0)

    def test_weighted_strategy(self) -> None:
        sources = [_src("a", [10.0], weight=3.0), _src("b", [20.0], weight=1.0)]
        result = combine_forecasts(sources, strategy="weighted")
        expected = (10.0 * 3.0 + 20.0 * 1.0) / 4.0
        assert result[0] == pytest.approx(expected)

    def test_median_strategy(self) -> None:
        sources = [_src("a", [1.0]), _src("b", [5.0]), _src("c", [3.0])]
        result = combine_forecasts(sources, strategy="median")
        assert result[0] == pytest.approx(3.0)

    def test_single_source_passthrough(self) -> None:
        sources = [_src("only", [1.0, 2.0, 3.0])]
        result = combine_forecasts(sources, strategy="mean")
        assert result == pytest.approx([1.0, 2.0, 3.0])

    def test_empty_sources_raises(self) -> None:
        with pytest.raises((ValueError, IndexError)):
            combine_forecasts([], strategy="mean")

    @pytest.mark.parametrize("strategy", ["mean", "weighted", "median"])
    def test_all_strategies_return_correct_length(self, strategy: str) -> None:
        sources = [_src("a", [1.0, 2.0, 3.0]), _src("b", [4.0, 5.0, 6.0])]
        result = combine_forecasts(sources, strategy=strategy)
        assert len(result) == 3


class TestWeightedAverageForecast:
    def test_equal_weights_gives_mean(self) -> None:
        sources = [_src("a", [10.0]), _src("b", [20.0])]
        result = weighted_average_forecast(sources)
        assert result[0] == pytest.approx(15.0)

    def test_zero_weight_excluded(self) -> None:
        sources = [_src("a", [10.0], weight=1.0), _src("b", [999.0], weight=0.0)]
        result = weighted_average_forecast(sources)
        assert result[0] == pytest.approx(10.0)


class TestMedianEnsemble:
    def test_even_number_of_sources_interpolated(self) -> None:
        sources = [_src("a", [2.0]), _src("b", [4.0])]
        result = median_ensemble(sources)
        assert result[0] == pytest.approx(3.0)

    def test_odd_number_of_sources_middle_value(self) -> None:
        sources = [_src("a", [1.0]), _src("b", [3.0]), _src("c", [5.0])]
        result = median_ensemble(sources)
        assert result[0] == pytest.approx(3.0)


class TestTrimOutlierForecasts:
    def test_trim_removes_extremes(self) -> None:
        sources = [_src(str(i), [float(i)]) for i in range(10)]
        trimmed = trim_outlier_forecasts(sources, percentile=10.0)
        assert len(trimmed) < len(sources)
