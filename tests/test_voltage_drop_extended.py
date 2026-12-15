"""Extended tests for app/voltage_drop.py – cable_resistance, voltage_drop_percent, three_phase."""

from __future__ import annotations

import pytest

from app.voltage_drop import (
    cable_resistance,
    voltage_drop_percent,
    voltage_drop_single_phase,
    voltage_drop_three_phase,
)

COPPER_RESISTIVITY = 1.72e-8


class TestCableResistanceExtended:
    def test_doubling_length_doubles_resistance(self) -> None:
        r1 = cable_resistance(10.0, 4.0)
        r2 = cable_resistance(20.0, 4.0)
        assert r2 == pytest.approx(2 * r1, rel=1e-6)

    def test_doubling_cross_section_halves_resistance(self) -> None:
        r1 = cable_resistance(10.0, 4.0)
        r2 = cable_resistance(10.0, 8.0)
        assert r2 == pytest.approx(r1 / 2, rel=1e-6)

    def test_zero_length_raises(self) -> None:
        with pytest.raises(ValueError, match="length_m"):
            cable_resistance(0.0, 4.0)

    def test_negative_length_raises(self) -> None:
        with pytest.raises(ValueError):
            cable_resistance(-5.0, 4.0)

    def test_zero_cross_section_raises(self) -> None:
        with pytest.raises(ValueError):
            cable_resistance(10.0, 0.0)

    def test_zero_resistivity_raises(self) -> None:
        with pytest.raises(ValueError):
            cable_resistance(10.0, 4.0, resistivity=0.0)

    @pytest.mark.parametrize("length,section", [(5.0, 2.5), (25.0, 10.0), (100.0, 16.0)])
    def test_various_sizes(self, length: float, section: float) -> None:
        result = cable_resistance(length, section)
        assert result > 0.0


class TestVoltageDropPercentExtended:
    def test_zero_drop_is_zero_percent(self) -> None:
        assert voltage_drop_percent(0.0, 230.0) == pytest.approx(0.0)

    def test_full_drop_is_100_percent(self) -> None:
        assert voltage_drop_percent(230.0, 230.0) == pytest.approx(100.0)

    def test_half_drop(self) -> None:
        assert voltage_drop_percent(115.0, 230.0) == pytest.approx(50.0)

    def test_typical_3_percent(self) -> None:
        assert voltage_drop_percent(6.9, 230.0) == pytest.approx(3.0)

    def test_zero_nominal_raises(self) -> None:
        with pytest.raises(ValueError):
            voltage_drop_percent(5.0, 0.0)

    def test_negative_nominal_raises(self) -> None:
        with pytest.raises(ValueError):
            voltage_drop_percent(5.0, -230.0)

    def test_negative_drop_raises(self) -> None:
        with pytest.raises(ValueError):
            voltage_drop_percent(-1.0, 230.0)


class TestVoltageDropThreePhaseExtended:
    def test_three_phase_larger_than_single_phase(self) -> None:
        """3-phase drop uses sqrt(3) factor so it exceeds single-phase for same resistance."""
        single = voltage_drop_single_phase(10.0, 1.0)
        three = voltage_drop_three_phase(10.0, 1.0)
        assert three > single

    def test_zero_current(self) -> None:
        assert voltage_drop_three_phase(0.0, 1.0) == pytest.approx(0.0)

    def test_negative_current_raises(self) -> None:
        with pytest.raises(ValueError):
            voltage_drop_three_phase(-5.0, 1.0)

    @pytest.mark.parametrize("current", [5.0, 10.0, 20.0, 50.0])
    def test_proportional_to_current(self, current: float) -> None:
        base_drop_per_amp = voltage_drop_three_phase(1.0, 1.0)
        result = voltage_drop_three_phase(current, 1.0)
        assert result == pytest.approx(base_drop_per_amp * current, rel=1e-3)
