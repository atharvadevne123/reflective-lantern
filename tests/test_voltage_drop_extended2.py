"""Extended tests (batch 2) for app.voltage_drop."""
import pytest

from app.voltage_drop import (
    cable_resistance,
    voltage_drop_percent,
    voltage_drop_single_phase,
    voltage_drop_three_phase,
)


class TestCableResistance:
    def test_proportional_to_length(self) -> None:
        r1 = cable_resistance(10.0, 2.5)
        r2 = cable_resistance(20.0, 2.5)
        assert r2 == pytest.approx(2 * r1)

    def test_larger_section_lower_resistance(self) -> None:
        r1 = cable_resistance(10.0, 2.5)
        r2 = cable_resistance(10.0, 5.0)
        assert r2 < r1

    def test_zero_length_raises(self) -> None:
        with pytest.raises(ValueError):
            cable_resistance(0.0, 2.5)

    def test_aluminium_higher_than_copper(self) -> None:
        from app.voltage_drop import ALUMINIUM_RESISTIVITY, COPPER_RESISTIVITY
        rc = cable_resistance(10.0, 2.5, COPPER_RESISTIVITY)
        ra = cable_resistance(10.0, 2.5, ALUMINIUM_RESISTIVITY)
        assert ra > rc


class TestVoltageDropSinglePhase:
    def test_zero_current_zero_drop(self) -> None:
        assert voltage_drop_single_phase(0.0, 1.0) == pytest.approx(0.0)

    def test_proportional_to_current(self) -> None:
        d1 = voltage_drop_single_phase(10.0, 1.0)
        d2 = voltage_drop_single_phase(20.0, 1.0)
        assert d2 == pytest.approx(2 * d1)

    def test_proportional_to_resistance(self) -> None:
        d1 = voltage_drop_single_phase(10.0, 1.0)
        d2 = voltage_drop_single_phase(10.0, 2.0)
        assert d2 == pytest.approx(2 * d1)

    def test_non_negative(self) -> None:
        result = voltage_drop_single_phase(15.0, 0.5)
        assert result >= 0.0


class TestVoltageDropThreePhase:
    def test_scaled_by_sqrt3_vs_single_phase(self) -> None:
        import math
        sp = voltage_drop_single_phase(10.0, 1.0)
        tp = voltage_drop_three_phase(10.0, 1.0)
        assert tp == pytest.approx(sp * math.sqrt(3), rel=1e-3)

    def test_proportional_to_current(self) -> None:
        d1 = voltage_drop_three_phase(10.0, 1.0)
        d2 = voltage_drop_three_phase(20.0, 1.0)
        assert d2 == pytest.approx(2 * d1, rel=1e-3)


class TestVoltageDropPercent:
    def test_known_value(self) -> None:
        # 11.5 V / 230 V * 100 = 5%
        assert voltage_drop_percent(11.5, 230.0) == pytest.approx(5.0)

    def test_zero_drop_zero_pct(self) -> None:
        assert voltage_drop_percent(0.0, 230.0) == pytest.approx(0.0)

    def test_proportional_to_drop(self) -> None:
        p1 = voltage_drop_percent(5.0, 230.0)
        p2 = voltage_drop_percent(10.0, 230.0)
        assert p2 == pytest.approx(2 * p1)
