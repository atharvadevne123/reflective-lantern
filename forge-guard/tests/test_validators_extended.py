"""Extended tests for forge-guard sensor validators."""

from __future__ import annotations

import pytest

from app.validators import (
    field_statistics,
    is_valid_sensor_reading,
    sanitize_sensor_reading,
    validate_batch,
    validate_sensor_reading,
)


def _valid_reading() -> dict:
    return {
        "temperature": 75.0,
        "pressure": 50.0,
        "vibration": 3.0,
        "cycle_time": 30.0,
        "tool_wear": 20.0,
        "power_consumption": 100.0,
        "humidity": 50.0,
    }


class TestValidateSensorReadingExtended:
    """Extended tests for validate_sensor_reading."""

    def test_valid_reading_no_errors(self):
        assert validate_sensor_reading(_valid_reading()) == []

    def test_missing_field_reported(self):
        data = {k: v for k, v in _valid_reading().items() if k != "temperature"}
        errors = validate_sensor_reading(data)
        assert any("temperature" in e for e in errors)

    def test_all_fields_missing(self):
        errors = validate_sensor_reading({})
        assert len(errors) == 7  # all 7 fields missing

    def test_nan_temperature_error(self):
        data = {**_valid_reading(), "temperature": float("nan")}
        errors = validate_sensor_reading(data)
        assert any("temperature" in e and "finite" in e for e in errors)

    def test_inf_pressure_error(self):
        data = {**_valid_reading(), "pressure": float("inf")}
        errors = validate_sensor_reading(data)
        assert any("pressure" in e for e in errors)

    def test_negative_inf_error(self):
        data = {**_valid_reading(), "vibration": float("-inf")}
        errors = validate_sensor_reading(data)
        assert any("vibration" in e for e in errors)

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("temperature", -100.0),
            ("temperature", 400.0),
            ("pressure", -1.0),
            ("pressure", 300.0),
            ("vibration", -0.1),
            ("vibration", 100.0),
            ("cycle_time", 0.0),
            ("tool_wear", -1.0),
            ("tool_wear", 600.0),
            ("power_consumption", -1.0),
            ("humidity", -1.0),
            ("humidity", 101.0),
        ],
    )
    def test_out_of_range_values(self, field, bad_value):
        data = {**_valid_reading(), field: bad_value}
        errors = validate_sensor_reading(data)
        assert any(field in e for e in errors)

    @pytest.mark.parametrize(
        "field,boundary_value",
        [
            ("temperature", -50.0),
            ("temperature", 300.0),
            ("pressure", 0.0),
            ("pressure", 200.0),
            ("vibration", 0.0),
            ("vibration", 50.0),
            ("humidity", 0.0),
            ("humidity", 100.0),
        ],
    )
    def test_boundary_values_valid(self, field, boundary_value):
        data = {**_valid_reading(), field: boundary_value}
        errors = validate_sensor_reading(data)
        assert all(field not in e for e in errors)

    def test_cross_field_high_vibration_low_cycle_time(self):
        data = {**_valid_reading(), "vibration": 45.0, "cycle_time": 0.5}
        errors = validate_sensor_reading(data)
        assert any("Implausible" in e or "vibration" in e for e in errors)

    def test_cross_field_normal_vibration_no_error(self):
        data = {**_valid_reading(), "vibration": 10.0, "cycle_time": 0.5}
        errors = validate_sensor_reading(data)
        assert len(errors) == 0


class TestIsValidSensorReadingExtended:
    def test_valid_returns_true(self):
        assert is_valid_sensor_reading(_valid_reading()) is True

    def test_invalid_returns_false(self):
        assert is_valid_sensor_reading({"temperature": -200.0}) is False

    def test_empty_returns_false(self):
        assert is_valid_sensor_reading({}) is False


class TestSanitizeSensorReadingExtended:
    def test_missing_field_filled_with_median(self):
        data = {k: v for k, v in _valid_reading().items() if k != "temperature"}
        result = sanitize_sensor_reading(data)
        assert "temperature" in result
        assert isinstance(result["temperature"], float)

    def test_all_valid_fields_preserved(self):
        data = _valid_reading()
        result = sanitize_sensor_reading(data)
        for k, v in data.items():
            assert result[k] == pytest.approx(v)

    def test_string_values_coerced_to_float(self):
        data = {**_valid_reading(), "temperature": "75.0"}
        result = sanitize_sensor_reading(data)
        assert isinstance(result["temperature"], float)
        assert result["temperature"] == 75.0

    def test_all_missing_returns_medians(self):
        result = sanitize_sensor_reading({})
        assert len(result) == 7
        assert result["temperature"] == 75.0

    def test_result_has_all_seven_fields(self):
        result = sanitize_sensor_reading(_valid_reading())
        assert len(result) == 7


class TestValidateBatchExtended:
    def test_all_valid_no_errors(self):
        records = [_valid_reading() for _ in range(5)]
        result = validate_batch(records)
        assert result["valid_count"] == 5
        assert result["invalid_count"] == 0
        assert result["errors"] == []

    def test_mixed_valid_invalid(self):
        records = [
            _valid_reading(),
            {"temperature": -200.0},
            _valid_reading(),
        ]
        result = validate_batch(records)
        assert result["valid_count"] == 2
        assert result["invalid_count"] == 1

    def test_error_index_matches(self):
        records = [_valid_reading(), {"temperature": -200.0}]
        result = validate_batch(records)
        assert result["errors"][0]["index"] == 1

    def test_total_matches_input_length(self):
        records = [_valid_reading()] * 10
        result = validate_batch(records)
        assert result["total"] == 10

    def test_empty_batch(self):
        result = validate_batch([])
        assert result["total"] == 0
        assert result["valid_count"] == 0
        assert result["invalid_count"] == 0

    def test_all_invalid(self):
        records = [{"temperature": -1000.0}] * 3
        result = validate_batch(records)
        assert result["valid_count"] == 0
        assert result["invalid_count"] == 3


class TestFieldStatisticsExtended:
    def test_single_value_statistics(self):
        records = [{"temperature": 50.0}]
        stats = field_statistics(records, "temperature")
        assert stats["mean"] == 50.0
        assert stats["min"] == 50.0
        assert stats["max"] == 50.0
        assert stats["std"] == 0.0

    def test_multiple_values(self):
        records = [{"temp": float(i)} for i in range(5)]
        stats = field_statistics(records, "temp")
        assert stats["mean"] == pytest.approx(2.0)
        assert stats["min"] == 0.0
        assert stats["max"] == 4.0

    def test_missing_field_returns_zeros(self):
        records = [{"other": 1.0}] * 5
        stats = field_statistics(records, "temperature")
        assert stats == {"mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}

    def test_nan_values_excluded(self):
        records = [{"temp": 50.0}, {"temp": float("nan")}, {"temp": 100.0}]
        stats = field_statistics(records, "temp")
        assert stats["mean"] == pytest.approx(75.0)

    def test_empty_records_zero_stats(self):
        stats = field_statistics([], "temperature")
        assert stats["mean"] == 0.0

    @pytest.mark.parametrize("n", [2, 5, 10, 50])
    def test_various_batch_sizes(self, n):
        records = [{"v": float(i)} for i in range(n)]
        stats = field_statistics(records, "v")
        assert stats["min"] == 0.0
        assert stats["max"] == float(n - 1)
