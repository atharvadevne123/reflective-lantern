"""Further extended sensor validator tests for Forge-Guard."""

from __future__ import annotations

import math

import pytest

from app.validators import (
    SENSOR_RANGES,
    clamp_reading,
    clamp_to_range,
    is_valid_sensor_reading,
    missing_rate,
    sensor_z_score,
    validate_sensor_reading,
    zscore_outlier,
)


VALID_READING = {
    "temperature": 25.0,
    "pressure": 10.0,
    "vibration": 1.5,
    "cycle_time": 30.0,
    "tool_wear": 50.0,
    "power_consumption": 100.0,
    "humidity": 45.0,
}


def test_valid_reading_returns_no_errors():
    errors = validate_sensor_reading(VALID_READING)
    assert errors == []


def test_is_valid_sensor_reading_true():
    assert is_valid_sensor_reading(VALID_READING) is True


def test_missing_field_error():
    partial = {k: v for k, v in VALID_READING.items() if k != "temperature"}
    errors = validate_sensor_reading(partial)
    assert any("temperature" in e for e in errors)


def test_temperature_out_of_range_high():
    reading = {**VALID_READING, "temperature": 350.0}
    errors = validate_sensor_reading(reading)
    assert any("temperature" in e for e in errors)


def test_temperature_out_of_range_low():
    reading = {**VALID_READING, "temperature": -100.0}
    errors = validate_sensor_reading(reading)
    assert any("temperature" in e for e in errors)


def test_nan_value_flagged():
    reading = {**VALID_READING, "pressure": float("nan")}
    errors = validate_sensor_reading(reading)
    assert any("pressure" in e for e in errors)


def test_inf_value_flagged():
    reading = {**VALID_READING, "vibration": float("inf")}
    errors = validate_sensor_reading(reading)
    assert any("vibration" in e for e in errors)


def test_cross_field_high_vibration_low_cycle_time():
    reading = {**VALID_READING, "vibration": 45.0, "cycle_time": 0.5}
    errors = validate_sensor_reading(reading)
    assert len(errors) >= 1


def test_sensor_z_score_zero_for_mean():
    result = sensor_z_score(100.0, mean=100.0, std=10.0)
    assert result == pytest.approx(0.0)


def test_sensor_z_score_positive_above_mean():
    result = sensor_z_score(110.0, mean=100.0, std=10.0)
    assert result == pytest.approx(1.0)


def test_sensor_z_score_negative_below_mean():
    result = sensor_z_score(90.0, mean=100.0, std=10.0)
    assert result == pytest.approx(-1.0)


def test_clamp_reading_within_range():
    result = clamp_reading(50.0, lo=0.0, hi=100.0)
    assert result == 50.0


def test_clamp_reading_above_max():
    result = clamp_reading(150.0, lo=0.0, hi=100.0)
    assert result == 100.0


def test_clamp_reading_below_min():
    result = clamp_reading(-10.0, lo=0.0, hi=100.0)
    assert result == 0.0


def test_missing_rate_no_missing():
    records = [{"temp": 25.0}, {"temp": 30.0}]
    rate = missing_rate(records, "temp")
    assert rate == 0.0


def test_missing_rate_all_missing():
    records = [{}, {}, {}]
    rate = missing_rate(records, "temp")
    assert rate == 1.0


def test_zscore_outlier_returns_bool_list():
    values = [100.0] * 19 + [5000.0]
    result = zscore_outlier(values, threshold=3.0)
    assert isinstance(result, list)
    assert all(isinstance(b, bool) for b in result)


def test_zscore_outlier_detects_extreme_value():
    values = [100.0] * 19 + [5000.0]
    result = zscore_outlier(values, threshold=3.0)
    assert result[-1] is True


@pytest.mark.parametrize(
    "field",
    list(SENSOR_RANGES.keys()),
)
def test_valid_boundary_values_pass(field):
    lo, hi = SENSOR_RANGES[field]
    for val in [lo, (lo + hi) / 2, hi]:
        reading = {**VALID_READING, field: val}
        errors = validate_sensor_reading(reading)
        field_errors = [e for e in errors if field in e and "out of range" in e]
        assert field_errors == [], f"Unexpected error for {field}={val}: {field_errors}"
