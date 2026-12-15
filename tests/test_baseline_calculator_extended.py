"""Extended tests for app/baseline_calculator.py – energy_savings, normalised_savings_percent, adjusted_baseline."""

from __future__ import annotations

import pytest

from app.baseline_calculator import (
    adjusted_baseline,
    energy_savings,
    mean_baseline,
    normalised_savings_percent,
)


class TestMeanBaseline:
    def test_uniform_series(self) -> None:
        assert mean_baseline([10.0, 10.0, 10.0]) == pytest.approx(10.0)

    def test_simple_average(self) -> None:
        assert mean_baseline([0.0, 100.0]) == pytest.approx(50.0)

    def test_single_value(self) -> None:
        assert mean_baseline([42.0]) == pytest.approx(42.0)

    def test_empty_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            mean_baseline([])

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([1.0, 2.0, 3.0], 2.0),
            ([5.0, 15.0], 10.0),
        ],
    )
    def test_parametrized(self, values: list[float], expected: float) -> None:
        assert mean_baseline(values) == pytest.approx(expected)


class TestAdjustedBaseline:
    def test_zero_x_gives_intercept(self) -> None:
        assert adjusted_baseline(100.0, 2.0, 0.0) == pytest.approx(100.0)

    def test_positive_slope(self) -> None:
        # 100 + 2*5 = 110
        assert adjusted_baseline(100.0, 2.0, 5.0) == pytest.approx(110.0)

    def test_negative_slope(self) -> None:
        assert adjusted_baseline(100.0, -2.0, 5.0) == pytest.approx(90.0)

    @pytest.mark.parametrize(
        "intercept,slope,x,expected",
        [
            (0.0, 1.0, 10.0, 10.0),
            (50.0, 0.5, 20.0, 60.0),
            (200.0, -1.0, 100.0, 100.0),
        ],
    )
    def test_parametrized(self, intercept: float, slope: float, x: float, expected: float) -> None:
        assert adjusted_baseline(intercept, slope, x) == pytest.approx(expected)


class TestEnergySavings:
    def test_positive_savings(self) -> None:
        assert energy_savings(100.0, 80.0) == pytest.approx(20.0)

    def test_negative_savings_regression(self) -> None:
        assert energy_savings(80.0, 100.0) == pytest.approx(-20.0)

    def test_no_change(self) -> None:
        assert energy_savings(100.0, 100.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "baseline,actual,expected",
        [
            (1000.0, 800.0, 200.0),
            (500.0, 500.0, 0.0),
            (300.0, 400.0, -100.0),
        ],
    )
    def test_parametrized(self, baseline: float, actual: float, expected: float) -> None:
        assert energy_savings(baseline, actual) == pytest.approx(expected)


class TestNormalisedSavingsPercent:
    def test_20_percent_saving(self) -> None:
        assert normalised_savings_percent(100.0, 80.0) == pytest.approx(20.0)

    def test_zero_saving(self) -> None:
        assert normalised_savings_percent(100.0, 100.0) == pytest.approx(0.0)

    def test_zero_baseline_returns_zero(self) -> None:
        assert normalised_savings_percent(0.0, 50.0) == pytest.approx(0.0)

    def test_negative_baseline_raises(self) -> None:
        with pytest.raises(ValueError):
            normalised_savings_percent(-10.0, 50.0)

    def test_negative_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            normalised_savings_percent(100.0, -10.0)

    @pytest.mark.parametrize(
        "baseline,actual,expected",
        [
            (200.0, 150.0, 25.0),
            (1000.0, 900.0, 10.0),
            (100.0, 0.0, 100.0),
        ],
    )
    def test_parametrized(self, baseline: float, actual: float, expected: float) -> None:
        assert normalised_savings_percent(baseline, actual) == pytest.approx(expected)
