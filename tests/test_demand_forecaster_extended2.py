"""Extended tests (batch 2) for app.demand_forecaster."""
import pytest

from app.demand_forecaster import (
    bias,
    forecast_accuracy_mape,
    mean_absolute_error,
    moving_average_forecast,
    naive_forecast,
)


class TestNaiveForecast:
    def test_flat_series_repeats_last(self) -> None:
        result = naive_forecast([10.0, 10.0, 10.0], 3)
        assert result == [10.0, 10.0, 10.0]

    def test_last_value_used(self) -> None:
        result = naive_forecast([5.0, 10.0, 15.0], 2)
        assert result == [15.0, 15.0]

    def test_horizon_length(self) -> None:
        result = naive_forecast([1.0, 2.0, 3.0], 5)
        assert len(result) == 5


class TestMovingAverageForecast:
    def test_flat_series_stable(self) -> None:
        result = moving_average_forecast([10.0] * 10, window=3, horizon=3)
        assert all(v == pytest.approx(10.0) for v in result)

    def test_horizon_length(self) -> None:
        result = moving_average_forecast([1.0, 2.0, 3.0, 4.0, 5.0], window=3, horizon=4)
        assert len(result) == 4

    def test_average_known_value(self) -> None:
        result = moving_average_forecast([10.0, 20.0, 30.0], window=3, horizon=1)
        assert result[0] == pytest.approx(20.0)


class TestMeanAbsoluteError:
    def test_perfect_forecast_zero_mae(self) -> None:
        assert mean_absolute_error([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]) == pytest.approx(0.0)

    def test_proportional_to_error(self) -> None:
        mae1 = mean_absolute_error([10.0, 10.0], [5.0, 5.0])
        mae2 = mean_absolute_error([10.0, 10.0], [0.0, 0.0])
        assert mae2 == pytest.approx(2 * mae1)

    def test_known_value(self) -> None:
        # (|10-8| + |20-22|) / 2 = 2
        assert mean_absolute_error([10.0, 20.0], [8.0, 22.0]) == pytest.approx(2.0)


class TestForecastAccuracyMape:
    def test_perfect_zero_mape(self) -> None:
        assert forecast_accuracy_mape([10.0, 20.0], [10.0, 20.0]) == pytest.approx(0.0)

    def test_non_negative(self) -> None:
        result = forecast_accuracy_mape([10.0, 20.0, 30.0], [9.0, 21.0, 31.0])
        assert result >= 0.0


class TestBias:
    def test_perfect_no_bias(self) -> None:
        assert bias([10.0, 20.0], [10.0, 20.0]) == pytest.approx(0.0)

    def test_over_forecast_positive_bias(self) -> None:
        result = bias([10.0, 10.0], [15.0, 15.0])
        assert result > 0.0

    def test_under_forecast_negative_bias(self) -> None:
        result = bias([10.0, 10.0], [5.0, 5.0])
        assert result < 0.0
