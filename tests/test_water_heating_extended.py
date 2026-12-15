"""Extended tests for app.water_heating – boiler_consumption, heat_pump_consumption, solar_fraction."""

from __future__ import annotations

import pytest

from app.water_heating import boiler_consumption, heat_pump_consumption, solar_fraction


class TestSolarFraction:
    def test_full_solar_coverage_returns_one(self) -> None:
        assert solar_fraction(1000.0, 1000.0) == pytest.approx(1.0)

    def test_half_coverage_returns_half(self) -> None:
        assert solar_fraction(500.0, 1000.0) == pytest.approx(0.5)

    def test_zero_solar_returns_zero(self) -> None:
        assert solar_fraction(0.0, 1000.0) == pytest.approx(0.0)

    def test_over_demand_clamped_to_one(self) -> None:
        assert solar_fraction(1200.0, 1000.0) == pytest.approx(1.0)

    def test_negative_solar_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(-100.0, 1000.0)

    def test_zero_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(100.0, 0.0)

    def test_negative_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(100.0, -500.0)

    @pytest.mark.parametrize(
        "solar,total,expected",
        [
            (300.0, 1000.0, 0.3),
            (600.0, 2000.0, 0.3),
            (750.0, 1500.0, 0.5),
        ],
    )
    def test_parametrized(self, solar: float, total: float, expected: float) -> None:
        assert solar_fraction(solar, total) == pytest.approx(expected, rel=1e-5)


class TestBoilerConsumptionExtended:
    def test_perfect_efficiency(self) -> None:
        assert boiler_consumption(100.0, 1.0) == pytest.approx(100.0)

    def test_90_percent_efficiency(self) -> None:
        assert boiler_consumption(90.0, 0.9) == pytest.approx(100.0)

    def test_zero_demand(self) -> None:
        assert boiler_consumption(0.0, 0.9) == pytest.approx(0.0)

    def test_negative_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            boiler_consumption(-10.0, 0.9)

    def test_zero_efficiency_raises(self) -> None:
        with pytest.raises(ValueError):
            boiler_consumption(100.0, 0.0)

    def test_above_1_efficiency_raises(self) -> None:
        with pytest.raises(ValueError):
            boiler_consumption(100.0, 1.1)

    @pytest.mark.parametrize("eff", [0.70, 0.85, 0.95])
    def test_various_efficiencies(self, eff: float) -> None:
        result = boiler_consumption(100.0, eff)
        assert result == pytest.approx(100.0 / eff, rel=1e-5)


class TestHeatPumpConsumptionExtended:
    def test_cop_3_gives_third_consumption(self) -> None:
        assert heat_pump_consumption(300.0, 3.0) == pytest.approx(100.0)

    def test_zero_demand(self) -> None:
        assert heat_pump_consumption(0.0, 3.0) == pytest.approx(0.0)

    def test_negative_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            heat_pump_consumption(-10.0, 3.0)

    def test_cop_below_1_raises(self) -> None:
        with pytest.raises(ValueError):
            heat_pump_consumption(100.0, 0.5)

    def test_cop_exactly_1(self) -> None:
        assert heat_pump_consumption(100.0, 1.0) == pytest.approx(100.0)

    @pytest.mark.parametrize("cop", [2.0, 3.0, 4.5])
    def test_various_cops(self, cop: float) -> None:
        result = heat_pump_consumption(100.0, cop)
        assert result == pytest.approx(100.0 / cop, rel=1e-5)
