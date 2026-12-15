"""Extended tests for app/weather_normalization.py – heating_degree_days, cooling_degree_days, normalization_factor."""

from __future__ import annotations

import pytest

from app.weather_normalization import (
    cooling_degree_days,
    heating_degree_days,
    normalization_factor,
)


class TestHeatingDegreeDays:
    def test_all_below_base(self) -> None:
        # base=15.5; temps all -5 → 20.5 HDD each
        result = heating_degree_days([-5.0, -5.0], base_temperature_c=15.5)
        assert result == pytest.approx(41.0)

    def test_all_above_base_is_zero(self) -> None:
        result = heating_degree_days([20.0, 25.0], base_temperature_c=15.5)
        assert result == pytest.approx(0.0)

    def test_empty_list(self) -> None:
        assert heating_degree_days([]) == pytest.approx(0.0)

    def test_exactly_at_base(self) -> None:
        assert heating_degree_days([15.5], base_temperature_c=15.5) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "temps,base,expected",
        [
            ([0.0, 0.0, 0.0], 15.0, 45.0),
            ([10.0, 15.0, 20.0], 15.0, 5.0),
            ([-10.0, 5.0, 15.0], 15.0, 35.0),
        ],
    )
    def test_parametrized(self, temps: list[float], base: float, expected: float) -> None:
        assert heating_degree_days(temps, base_temperature_c=base) == pytest.approx(expected)


class TestCoolingDegreeDays:
    def test_all_above_base(self) -> None:
        result = cooling_degree_days([20.0, 25.0], base_temperature_c=15.0)
        assert result == pytest.approx(15.0)

    def test_all_below_base_is_zero(self) -> None:
        result = cooling_degree_days([0.0, 10.0], base_temperature_c=15.0)
        assert result == pytest.approx(0.0)

    def test_empty_list(self) -> None:
        assert cooling_degree_days([]) == pytest.approx(0.0)

    def test_exactly_at_base(self) -> None:
        assert cooling_degree_days([15.0], base_temperature_c=15.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "temps,base,expected",
        [
            ([20.0, 25.0, 30.0], 20.0, 15.0),
            ([15.0, 20.0, 25.0], 20.0, 5.0),
        ],
    )
    def test_parametrized(self, temps: list[float], base: float, expected: float) -> None:
        assert cooling_degree_days(temps, base_temperature_c=base) == pytest.approx(expected)


class TestNormalizationFactor:
    def test_equal_periods_returns_one(self) -> None:
        assert normalization_factor(100.0, 100.0) == pytest.approx(1.0)

    def test_warmer_current_above_one(self) -> None:
        # baseline=120 HDD, current=80 HDD → factor=1.5 (current was milder)
        assert normalization_factor(120.0, 80.0) == pytest.approx(1.5)

    def test_colder_current_below_one(self) -> None:
        # baseline=80, current=120 → factor=0.6667
        assert normalization_factor(80.0, 120.0) == pytest.approx(0.6667, rel=1e-3)

    def test_zero_current_returns_one(self) -> None:
        assert normalization_factor(100.0, 0.0) == pytest.approx(1.0)

    def test_negative_baseline_raises(self) -> None:
        with pytest.raises(ValueError):
            normalization_factor(-10.0, 100.0)

    def test_negative_current_raises(self) -> None:
        with pytest.raises(ValueError):
            normalization_factor(100.0, -10.0)

    @pytest.mark.parametrize(
        "baseline,current",
        [(50.0, 100.0), (200.0, 100.0), (100.0, 150.0)],
    )
    def test_reciprocal_relationship(self, baseline: float, current: float) -> None:
        f1 = normalization_factor(baseline, current)
        f2 = normalization_factor(current, baseline)
        assert f1 * f2 == pytest.approx(1.0, rel=1e-3)
