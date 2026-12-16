"""Extended tests (batch 2) for app.fuel_cell."""

from __future__ import annotations

import pytest

from app.fuel_cell import (
    cell_voltage,
    fuel_cell_efficiency,
    stack_power,
    stack_voltage,
    water_production_rate,
)


class TestCellVoltage:
    def test_no_losses_returns_open_circuit(self) -> None:
        assert cell_voltage(1.2, 0.0, 0.0) == pytest.approx(1.2)

    def test_losses_reduce_voltage(self) -> None:
        result = cell_voltage(1.2, 0.1, 0.05)
        assert result < 1.2

    def test_all_losses_reduce_proportionally(self) -> None:
        result = cell_voltage(1.2, 0.1, 0.1, 0.05)
        expected = 1.2 - 0.1 - 0.1 - 0.05
        assert result == pytest.approx(expected)

    @pytest.mark.parametrize("ocv,act,ohm,conc,expected", [
        (1.0, 0.0, 0.0, 0.0, 1.0),
        (1.5, 0.2, 0.1, 0.0, 1.2),
    ])
    def test_parametrized(
        self, ocv: float, act: float, ohm: float, conc: float, expected: float
    ) -> None:
        assert cell_voltage(ocv, act, ohm, conc) == pytest.approx(expected)


class TestStackPower:
    def test_proportional_to_cells(self) -> None:
        p1 = stack_power(0.7, 10.0, 1)
        p10 = stack_power(0.7, 10.0, 10)
        assert p10 == pytest.approx(10 * p1)

    def test_proportional_to_current(self) -> None:
        p1 = stack_power(0.7, 5.0, 10)
        p2 = stack_power(0.7, 10.0, 10)
        assert p2 == pytest.approx(2 * p1)

    @pytest.mark.parametrize("v,i,n,expected", [
        (1.0, 1.0, 1, 0.001),
        (0.8, 100.0, 50, 4.0),
    ])
    def test_parametrized(
        self, v: float, i: float, n: int, expected: float
    ) -> None:
        assert stack_power(v, i, n) == pytest.approx(expected)


class TestFuelCellEfficiency:
    def test_returns_between_zero_and_one(self) -> None:
        eff = fuel_cell_efficiency(0.8)
        assert 0.0 < eff < 1.0

    def test_higher_voltage_higher_efficiency(self) -> None:
        low = fuel_cell_efficiency(0.5)
        high = fuel_cell_efficiency(1.0)
        assert high > low


class TestStackVoltage:
    def test_proportional_to_cells(self) -> None:
        v1 = stack_voltage(0.8, 1)
        v10 = stack_voltage(0.8, 10)
        assert v10 == pytest.approx(10 * v1)

    def test_zero_cells_raises(self) -> None:
        with pytest.raises(ValueError):
            stack_voltage(0.8, 0)


class TestWaterProductionRate:
    def test_zero_hydrogen_zero_water(self) -> None:
        assert water_production_rate(0.0) == pytest.approx(0.0)

    def test_proportional_to_hydrogen(self) -> None:
        r1 = water_production_rate(1.0)
        r2 = water_production_rate(2.0)
        assert r2 == pytest.approx(2 * r1)

    def test_positive_hydrogen_positive_water(self) -> None:
        assert water_production_rate(0.5) > 0.0
