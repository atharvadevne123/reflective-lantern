"""Extended tests (batch 2) for app.water_heating."""

from __future__ import annotations

import pytest

from app.water_heating import (
    boiler_consumption,
    energy_to_heat_water,
    heat_pump_consumption,
    solar_fraction,
)


class TestEnergyToHeatWater:
    def test_zero_litres_zero_energy(self) -> None:
        assert energy_to_heat_water(0.0, 10.0, 60.0) == pytest.approx(0.0)

    def test_proportional_to_litres(self) -> None:
        e1 = energy_to_heat_water(100.0, 10.0, 60.0)
        e2 = energy_to_heat_water(200.0, 10.0, 60.0)
        assert e2 == pytest.approx(2 * e1)

    def test_larger_delta_t_more_energy(self) -> None:
        e1 = energy_to_heat_water(100.0, 10.0, 50.0)
        e2 = energy_to_heat_water(100.0, 10.0, 70.0)
        assert e2 > e1

    def test_same_temp_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_heat_water(100.0, 50.0, 50.0)


class TestBoilerConsumption:
    def test_perfect_efficiency_returns_useful(self) -> None:
        assert boiler_consumption(100.0, 1.0) == pytest.approx(100.0)

    def test_90_pct_efficiency_more_consumption(self) -> None:
        result = boiler_consumption(100.0, 0.9)
        assert result > 100.0

    def test_proportional_to_useful(self) -> None:
        c1 = boiler_consumption(50.0, 0.9)
        c2 = boiler_consumption(100.0, 0.9)
        assert c2 == pytest.approx(2 * c1)

    @pytest.mark.parametrize("useful,eff,expected", [
        (100.0, 0.5, 200.0),
        (200.0, 0.8, 250.0),
    ])
    def test_parametrized(self, useful: float, eff: float, expected: float) -> None:
        assert boiler_consumption(useful, eff) == pytest.approx(expected)


class TestHeatPumpConsumption:
    def test_higher_cop_less_consumption(self) -> None:
        c1 = heat_pump_consumption(100.0, cop=2.0)
        c2 = heat_pump_consumption(100.0, cop=4.0)
        assert c2 < c1

    def test_proportional_to_useful(self) -> None:
        c1 = heat_pump_consumption(50.0, cop=3.0)
        c2 = heat_pump_consumption(100.0, cop=3.0)
        assert c2 == pytest.approx(2 * c1)

    @pytest.mark.parametrize("useful,cop,expected", [
        (90.0, 3.0, 30.0),
        (100.0, 4.0, 25.0),
    ])
    def test_parametrized(self, useful: float, cop: float, expected: float) -> None:
        assert heat_pump_consumption(useful, cop) == pytest.approx(expected)


class TestSolarFraction:
    def test_full_solar_returns_one(self) -> None:
        assert solar_fraction(100.0, 100.0) == pytest.approx(1.0)

    def test_zero_solar_returns_zero(self) -> None:
        assert solar_fraction(0.0, 100.0) == pytest.approx(0.0)

    def test_proportional(self) -> None:
        assert solar_fraction(50.0, 100.0) == pytest.approx(0.5)

    def test_result_clamped_to_one(self) -> None:
        result = solar_fraction(150.0, 100.0)
        assert result <= 1.0
