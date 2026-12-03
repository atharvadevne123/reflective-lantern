"""Extended tests for fleet-mind app/validation_helpers.py."""

from __future__ import annotations

from datetime import date

import pytest

from app.validation_helpers import (
    all_valid,
    validate_battery_voltage,
    validate_date_range,
    validate_engine_temp,
    validate_odometer,
    validate_vehicle_id,
)


class TestValidateOdometerExtended:
    def test_zero_reading_valid(self) -> None:
        assert validate_odometer(0.0) == []

    def test_at_max_boundary_valid(self) -> None:
        assert validate_odometer(2_000_000.0) == []

    def test_above_max_boundary_invalid(self) -> None:
        errors = validate_odometer(2_000_001.0)
        assert len(errors) > 0

    def test_equal_previous_valid(self) -> None:
        assert validate_odometer(5000.0, previous_km=5000.0) == []

    def test_one_above_previous_valid(self) -> None:
        assert validate_odometer(5001.0, previous_km=5000.0) == []

    def test_error_message_contains_values(self) -> None:
        errors = validate_odometer(1000.0, previous_km=5000.0)
        combined = " ".join(errors)
        assert "1000" in combined or "5000" in combined

    def test_multiple_errors(self) -> None:
        # negative odometer is also less than a positive previous
        errors = validate_odometer(-10.0, previous_km=100.0)
        assert len(errors) >= 2


class TestValidateEngineTempExtended:
    def test_at_lower_boundary_valid(self) -> None:
        assert validate_engine_temp(-40.0) == []

    def test_at_upper_boundary_valid(self) -> None:
        assert validate_engine_temp(300.0) == []

    def test_just_below_min_invalid(self) -> None:
        errors = validate_engine_temp(-40.01)
        assert len(errors) > 0

    def test_just_above_max_invalid(self) -> None:
        errors = validate_engine_temp(300.01)
        assert len(errors) > 0

    def test_typical_operating_temp(self) -> None:
        assert validate_engine_temp(95.0) == []

    def test_error_contains_temp_value(self) -> None:
        errors = validate_engine_temp(-100.0)
        assert any("-100" in e for e in errors)


class TestValidateBatteryVoltageExtended:
    def test_zero_voltage_valid(self) -> None:
        assert validate_battery_voltage(0.0) == []

    def test_at_max_boundary_valid(self) -> None:
        assert validate_battery_voltage(48.0) == []

    def test_just_above_max_invalid(self) -> None:
        errors = validate_battery_voltage(48.01)
        assert len(errors) > 0

    def test_typical_12v_valid(self) -> None:
        assert validate_battery_voltage(12.0) == []

    def test_typical_24v_valid(self) -> None:
        assert validate_battery_voltage(24.0) == []

    @pytest.mark.parametrize("v", [0.0, 12.0, 24.0, 36.0, 48.0])
    def test_valid_voltages(self, v: float) -> None:
        assert validate_battery_voltage(v) == []


class TestValidateDateRangeExtended:
    def test_same_day_valid(self) -> None:
        d = date(2026, 6, 1)
        assert validate_date_range(d, d) == []

    def test_exactly_5_years_valid(self) -> None:
        start = date(2021, 1, 1)
        end = date(2025, 12, 31)
        assert validate_date_range(start, end) == []

    def test_beyond_5_years_invalid(self) -> None:
        start = date(2020, 1, 1)
        end = date(2026, 1, 2)
        errors = validate_date_range(start, end)
        assert len(errors) > 0

    def test_one_day_range_valid(self) -> None:
        start = date(2026, 1, 1)
        end = date(2026, 1, 2)
        assert validate_date_range(start, end) == []

    def test_error_message_dates(self) -> None:
        start = date(2026, 6, 1)
        end = date(2026, 1, 1)
        errors = validate_date_range(start, end)
        assert len(errors) > 0


class TestValidateVehicleIdExtended:
    def test_at_max_length_valid(self) -> None:
        assert validate_vehicle_id("x" * 50) == []

    def test_one_over_max_length_invalid(self) -> None:
        errors = validate_vehicle_id("x" * 51)
        assert len(errors) > 0

    def test_whitespace_only_invalid(self) -> None:
        errors = validate_vehicle_id("   ")
        assert len(errors) > 0

    def test_single_char_valid(self) -> None:
        assert validate_vehicle_id("A") == []

    def test_alphanumeric_id_valid(self) -> None:
        assert validate_vehicle_id("VH-2026-001") == []

    @pytest.mark.parametrize("vid", ["VH-001", "TRUCK-42", "BUS_99"])
    def test_typical_ids_valid(self, vid: str) -> None:
        assert validate_vehicle_id(vid) == []


class TestAllValidExtended:
    def test_empty_list_true(self) -> None:
        assert all_valid([]) is True

    def test_multiple_empty_lists_true(self) -> None:
        assert all_valid([[], [], []]) is True

    def test_multiple_errors_false(self) -> None:
        assert all_valid([["e1"], ["e2"]]) is False

    def test_mixed_empty_and_errors_false(self) -> None:
        assert all_valid([[], ["error"], []]) is False

    def test_single_empty_list_true(self) -> None:
        assert all_valid([[]]) is True
