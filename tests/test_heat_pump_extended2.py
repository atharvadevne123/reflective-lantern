"""Extended tests (batch 2) for app.heat_pump."""

from __future__ import annotations

import pytest

from app.heat_pump import (
    HeatPumpType,
    carnot_cop,
    electricity_for_heat,
    heat_delivered_kwh,
    realistic_cop,
)


class TestCarnotCop:
    def test_larger_temperature_diff_lower_cop(self) -> None:
        cop_small_diff = carnot_cop(5.0, 40.0)
        cop_large_diff = carnot_cop(5.0, 60.0)
        assert cop_small_diff > cop_large_diff

    def test_returns_positive(self) -> None:
        assert carnot_cop(0.0, 50.0) > 0.0

    def test_same_temp_raises_or_inf(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            carnot_cop(20.0, 20.0)

    @pytest.mark.parametrize("source,sink", [
        (-10.0, 35.0),
        (5.0, 55.0),
        (15.0, 45.0),
    ])
    def test_various_temps_return_float(self, source: float, sink: float) -> None:
        result = carnot_cop(source, sink)
        assert isinstance(result, float)
        assert result > 0.0


class TestHeatDeliveredKwh:
    def test_proportional_to_electricity(self) -> None:
        h1 = heat_delivered_kwh(1.0, cop=3.0)
        h2 = heat_delivered_kwh(2.0, cop=3.0)
        assert h2 == pytest.approx(2 * h1)

    def test_proportional_to_cop(self) -> None:
        h1 = heat_delivered_kwh(1.0, cop=2.0)
        h3 = heat_delivered_kwh(1.0, cop=6.0)
        assert h3 == pytest.approx(3 * h1)

    def test_zero_electricity_zero_heat(self) -> None:
        assert heat_delivered_kwh(0.0, cop=3.0) == pytest.approx(0.0)

    @pytest.mark.parametrize("elec,cop,expected", [
        (10.0, 3.0, 30.0),
        (5.0, 4.0, 20.0),
    ])
    def test_parametrized(self, elec: float, cop: float, expected: float) -> None:
        assert heat_delivered_kwh(elec, cop) == pytest.approx(expected)


class TestElectricityForHeat:
    def test_inverse_of_heat_delivered(self) -> None:
        heat = 30.0
        cop = 3.0
        elec = electricity_for_heat(heat, cop)
        assert heat_delivered_kwh(elec, cop) == pytest.approx(heat)

    def test_zero_heat_zero_electricity(self) -> None:
        assert electricity_for_heat(0.0, cop=3.0) == pytest.approx(0.0)

    def test_higher_cop_less_electricity(self) -> None:
        e1 = electricity_for_heat(100.0, cop=2.0)
        e2 = electricity_for_heat(100.0, cop=4.0)
        assert e2 < e1


class TestRealisticCop:
    def test_less_than_carnot(self) -> None:
        carnot = carnot_cop(5.0, 45.0)
        real = realistic_cop(5.0, 45.0)
        assert real < carnot

    def test_returns_positive(self) -> None:
        assert realistic_cop(5.0, 45.0) > 0.0

    def test_higher_source_temp_higher_cop(self) -> None:
        low = realistic_cop(0.0, 45.0)
        high = realistic_cop(10.0, 45.0)
        assert high > low


class TestHeatPumpType:
    def test_expected_types_exist(self) -> None:
        values = {e.value for e in HeatPumpType}
        assert len(values) >= 2
