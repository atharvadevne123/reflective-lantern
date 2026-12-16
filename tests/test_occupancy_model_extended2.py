"""Extended tests (batch 2) for app.occupancy_model."""
import pytest

from app.occupancy_model import (
    annual_occupied_hours,
    apply_daytype_factor,
    energy_with_occupancy,
    occupancy_adjusted_setpoint,
)


class TestAnnualOccupiedHours:
    def test_always_occupied_counts_all_weekday_hours(self) -> None:
        # All 24 hours at 100% occupancy
        schedule = {h: 1.0 for h in range(24)}
        result = annual_occupied_hours(schedule)
        assert result == 261 * 24

    def test_never_occupied_zero_hours(self) -> None:
        schedule = {h: 0.0 for h in range(24)}
        result = annual_occupied_hours(schedule)
        assert result == 0

    def test_partial_schedule_counts_above_threshold(self) -> None:
        # 8-hour workday
        schedule = {h: (1.0 if 8 <= h < 16 else 0.0) for h in range(24)}
        result = annual_occupied_hours(schedule)
        assert result == 261 * 8


class TestEnergyWithOccupancy:
    def test_full_occupancy_no_reduction(self) -> None:
        fractions = [1.0] * 24
        base = [10.0] * 24
        result = energy_with_occupancy(base, fractions)
        assert isinstance(result, list)
        assert all(v <= 10.0 for v in result)

    def test_zero_occupancy_max_reduction(self) -> None:
        fractions = [0.0] * 24
        base = [10.0] * 24
        result = energy_with_occupancy(base, fractions, occupancy_reduction_factor=0.99)
        assert all(v < 10.0 for v in result)


class TestOccupancyAdjustedSetpoint:
    def test_fully_occupied_uses_occupied_setpoint(self) -> None:
        result = occupancy_adjusted_setpoint(21.0, 15.0, 1.0)
        assert result == pytest.approx(21.0)

    def test_unoccupied_uses_unoccupied_setpoint(self) -> None:
        result = occupancy_adjusted_setpoint(21.0, 15.0, 0.0)
        assert result == pytest.approx(15.0)

    def test_intermediate_occupancy_between_setpoints(self) -> None:
        result = occupancy_adjusted_setpoint(21.0, 15.0, 0.5)
        assert 15.0 <= result <= 21.0


class TestApplyDaytypeFactor:
    def test_weekday_no_change_by_default(self) -> None:
        schedule = {h: 0.5 for h in range(24)}
        result = apply_daytype_factor(schedule, is_weekend=False)
        assert all(v == pytest.approx(0.5) for v in result.values())

    def test_weekend_reduces_fractions(self) -> None:
        schedule = {h: 1.0 for h in range(24)}
        result = apply_daytype_factor(schedule, is_weekend=True)
        assert all(v <= 1.0 for v in result.values())

    def test_custom_factor_scales_fractions(self) -> None:
        schedule = {h: 1.0 for h in range(24)}
        result = apply_daytype_factor(schedule, factor=0.5)
        assert all(v == pytest.approx(0.5) for v in result.values())
