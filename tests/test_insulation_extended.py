"""Extended tests for thermal_resistance_sum in app.insulation_calculator."""

from __future__ import annotations

import pytest

from app.insulation_calculator import thermal_resistance_sum


class TestThermalResistanceSum:
    def test_empty_list_returns_zero(self) -> None:
        assert thermal_resistance_sum([]) == 0.0

    def test_single_layer(self) -> None:
        assert thermal_resistance_sum([2.5]) == pytest.approx(2.5)

    def test_two_layers_summed(self) -> None:
        assert thermal_resistance_sum([1.0, 2.0]) == pytest.approx(3.0)

    def test_negative_r_value_raises(self) -> None:
        with pytest.raises(ValueError):
            thermal_resistance_sum([1.0, -0.5, 2.0])

    def test_zero_r_value_allowed(self) -> None:
        assert thermal_resistance_sum([0.0, 1.5]) == pytest.approx(1.5)

    @pytest.mark.parametrize(
        "r_values,expected",
        [
            ([0.3, 1.5, 0.2], 2.0),
            ([0.1, 0.1, 0.1], 0.3),
            ([5.0, 3.0, 2.0], 10.0),
            ([0.0], 0.0),
        ],
    )
    def test_parametrized(self, r_values: list[float], expected: float) -> None:
        assert thermal_resistance_sum(r_values) == pytest.approx(expected, rel=1e-5)
