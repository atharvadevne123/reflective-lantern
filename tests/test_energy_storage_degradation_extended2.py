"""Extended tests (batch 2) for app.energy_storage_degradation."""
import pytest

from app.energy_storage_degradation import (
    calendar_degradation,
    cycle_degradation,
    cycles_to_eol,
    remaining_capacity,
    state_of_health,
)


class TestStateOfHealth:
    def test_new_battery_full_soh(self) -> None:
        assert state_of_health(100.0, 100.0) == pytest.approx(1.0)

    def test_half_capacity_half_soh(self) -> None:
        assert state_of_health(50.0, 100.0) == pytest.approx(0.5)

    def test_soh_non_negative(self) -> None:
        result = state_of_health(80.0, 100.0)
        assert result >= 0.0

    def test_proportional_to_current_capacity(self) -> None:
        s1 = state_of_health(60.0, 100.0)
        s2 = state_of_health(80.0, 100.0)
        assert s2 > s1


class TestCycleDegradation:
    def test_no_cycles_no_degradation(self) -> None:
        assert cycle_degradation(0, 3000) == pytest.approx(0.0)

    def test_full_cycles_full_degradation(self) -> None:
        # At nominal_cycles, degradation = EOL fraction
        result = cycle_degradation(3000, 3000)
        assert result > 0.0

    def test_proportional_to_cycles(self) -> None:
        d1 = cycle_degradation(500, 3000)
        d2 = cycle_degradation(1000, 3000)
        assert d2 == pytest.approx(2 * d1, rel=1e-3)


class TestCalendarDegradation:
    def test_no_years_no_degradation(self) -> None:
        assert calendar_degradation(0.0) == pytest.approx(0.0)

    def test_proportional_to_years(self) -> None:
        d1 = calendar_degradation(5.0)
        d2 = calendar_degradation(10.0)
        assert d2 == pytest.approx(2 * d1)

    def test_temperature_factor_increases_degradation(self) -> None:
        d1 = calendar_degradation(5.0, temperature_factor=1.0)
        d2 = calendar_degradation(5.0, temperature_factor=2.0)
        assert d2 > d1


class TestRemainingCapacity:
    def test_no_degradation_full_capacity(self) -> None:
        assert remaining_capacity(100.0, 0.0, 0.0) == pytest.approx(100.0)

    def test_degradation_reduces_capacity(self) -> None:
        result = remaining_capacity(100.0, 0.1, 0.05)
        assert result < 100.0

    def test_proportional_to_nameplate(self) -> None:
        r1 = remaining_capacity(100.0, 0.1, 0.05)
        r2 = remaining_capacity(200.0, 0.1, 0.05)
        assert r2 == pytest.approx(2 * r1)


class TestCyclesToEol:
    def test_no_cycles_full_remaining(self) -> None:
        result = cycles_to_eol(3000, 0, 0.0)
        assert result > 0.0

    def test_decreases_with_current_cycles(self) -> None:
        r1 = cycles_to_eol(3000, 0, 0.0)
        r2 = cycles_to_eol(3000, 500, 0.0)
        assert r2 < r1

    def test_non_negative(self) -> None:
        result = cycles_to_eol(3000, 2000, 5.0)
        assert result >= 0.0
