"""Extended tests for forecast_accuracy_mape in app.demand_forecaster."""

from __future__ import annotations

import pytest

from app.demand_forecaster import forecast_accuracy_mape


class TestForecastAccuracyMape:
    def test_perfect_forecast_returns_zero(self) -> None:
        actual = [100.0, 200.0, 300.0]
        assert forecast_accuracy_mape(actual, actual) == pytest.approx(0.0)

    def test_ten_pct_overforecast(self) -> None:
        actual = [100.0, 100.0]
        predicted = [110.0, 110.0]
        assert forecast_accuracy_mape(actual, predicted) == pytest.approx(10.0)

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError):
            forecast_accuracy_mape([1.0, 2.0], [1.0])

    def test_empty_lists_raise(self) -> None:
        with pytest.raises(ValueError):
            forecast_accuracy_mape([], [])

    def test_zero_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            forecast_accuracy_mape([0.0, 100.0], [0.0, 100.0])

    @pytest.mark.parametrize(
        "actual,predicted,expected_pct",
        [
            ([100.0], [90.0], 10.0),
            ([200.0, 100.0], [220.0, 90.0], 15.0),
            ([50.0, 50.0], [50.0, 50.0], 0.0),
        ],
    )
    def test_parametrized(
        self,
        actual: list[float],
        predicted: list[float],
        expected_pct: float,
    ) -> None:
        assert forecast_accuracy_mape(actual, predicted) == pytest.approx(
            expected_pct, rel=1e-5
        )
