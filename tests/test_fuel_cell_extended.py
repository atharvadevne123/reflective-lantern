"""Extended tests for fuel_cell_cop in app.fuel_cell."""

from __future__ import annotations

import pytest

from app.fuel_cell import fuel_cell_cop


class TestFuelCellCop:
    def test_typical_chp_cop(self) -> None:
        result = fuel_cell_cop(500.0, 300.0, 1000.0)
        assert result == pytest.approx(0.8)

    def test_electrical_only_output(self) -> None:
        result = fuel_cell_cop(600.0, 0.0, 1000.0)
        assert result == pytest.approx(0.6)

    def test_zero_hydrogen_input_raises(self) -> None:
        with pytest.raises(ValueError):
            fuel_cell_cop(500.0, 300.0, 0.0)

    def test_negative_electrical_raises(self) -> None:
        with pytest.raises(ValueError):
            fuel_cell_cop(-100.0, 300.0, 1000.0)

    def test_negative_heat_raises(self) -> None:
        with pytest.raises(ValueError):
            fuel_cell_cop(500.0, -50.0, 1000.0)

    def test_zero_outputs_gives_zero_cop(self) -> None:
        assert fuel_cell_cop(0.0, 0.0, 1000.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "elec,heat,h2,expected",
        [
            (400.0, 400.0, 1000.0, 0.8),
            (300.0, 500.0, 1000.0, 0.8),
            (200.0, 100.0, 500.0, 0.6),
        ],
    )
    def test_parametrized(
        self, elec: float, heat: float, h2: float, expected: float
    ) -> None:
        assert fuel_cell_cop(elec, heat, h2) == pytest.approx(expected, rel=1e-5)
