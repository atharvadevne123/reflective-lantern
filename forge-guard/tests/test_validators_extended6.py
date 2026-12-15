"""Extended tests for forge-guard sensor validators."""

from __future__ import annotations

import math

import pytest

from app.validators import (
    SENSOR_RANGES,
    clamp_to_range,
    is_valid_sensor_reading,
    sanitize_sensor_reading,
    sensor_drift_detected,
    sensor_z_score,
    validate_sensor_reading,
)

VALID_READING = {
    "temperature": 80.0,
    "pressure": 50.0,
    "vibration": 3.0,
    "cycle_time": 30.0,
    "tool_wear": 20.0,
    "power_consumption": 100.0,
    "humidity": 50.0,
}


# ---------------------------------------------------------------------------
# validate_sensor_reading
# ---------------------------------------------------------------------------


def test_validate_sensor_reading_valid():
    assert validate_sensor_reading(VALID_READING) == []


def test_validate_sensor_reading_missing_field():
    data = {k: v for k, v in VALID_READING.items() if k != "temperature"}
    errors = validate_sensor_reading(data)
    assert any("temperature" in e for e in errors)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("temperature", -100.0),
        ("pressure", 300.0),
        ("vibration", -1.0),
        ("humidity", 101.0),
    ],
)
def test_validate_sensor_reading_out_of_range(field, bad_value):
    data = {**VALID_READING, field: bad_value}
    errors = validate_sensor_reading(data)
    assert any(field in e for e in errors)


def test_validate_sensor_reading_nan():
    data = {**VALID_READING, "temperature": math.nan}
    errors = validate_sensor_reading(data)
    assert any("temperature" in e for e in errors)


def test_validate_sensor_reading_inf():
    data = {**VALID_READING, "pressure": math.inf}
    errors = validate_sensor_reading(data)
    assert any("pressure" in e for e in errors)


def test_validate_sensor_reading_cross_field():
    # vibration > 40 AND cycle_time < 1 → cross-field error
    data = {**VALID_READING, "vibration": 45.0, "cycle_time": 0.5}
    errors = validate_sensor_reading(data)
    assert any("Implausible" in e for e in errors)


# ---------------------------------------------------------------------------
# is_valid_sensor_reading
# ---------------------------------------------------------------------------


def test_is_valid_sensor_reading_true():
    assert is_valid_sensor_reading(VALID_READING) is True


def test_is_valid_sensor_reading_false():
    assert is_valid_sensor_reading({**VALID_READING, "humidity": 999.0}) is False


# ---------------------------------------------------------------------------
# sanitize_sensor_reading
# ---------------------------------------------------------------------------


def test_sanitize_sensor_reading_fills_missing():
    data = {k: v for k, v in VALID_READING.items() if k != "temperature"}
    result = sanitize_sensor_reading(data)
    assert "temperature" in result
    assert math.isfinite(result["temperature"])


def test_sanitize_sensor_reading_clamps_high():
    data = {**VALID_READING, "temperature": 500.0}
    result = sanitize_sensor_reading(data)
    assert result["temperature"] <= SENSOR_RANGES["temperature"][1]


def test_sanitize_sensor_reading_clamps_low():
    data = {**VALID_READING, "pressure": -10.0}
    result = sanitize_sensor_reading(data)
    assert result["pressure"] >= SENSOR_RANGES["pressure"][0]


# ---------------------------------------------------------------------------
# sensor_z_score
# ---------------------------------------------------------------------------


def test_sensor_z_score_typical():
    assert sensor_z_score(10.0, 10.0, 2.0) == pytest.approx(0.0)
    assert sensor_z_score(12.0, 10.0, 2.0) == pytest.approx(1.0)
    assert sensor_z_score(8.0, 10.0, 2.0) == pytest.approx(-1.0)


def test_sensor_z_score_zero_std_raises():
    with pytest.raises(ValueError, match="positive"):
        sensor_z_score(10.0, 10.0, 0.0)


# ---------------------------------------------------------------------------
# clamp_to_range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("temperature", -100.0, -50.0),
        ("temperature", 500.0, 300.0),
        ("humidity", 50.0, 50.0),
    ],
)
def test_clamp_to_range(field, value, expected):
    assert clamp_to_range(field, value) == expected


def test_clamp_to_range_unknown_field():
    with pytest.raises(KeyError):
        clamp_to_range("unknown_sensor", 10.0)


# ---------------------------------------------------------------------------
# sensor_drift_detected
# ---------------------------------------------------------------------------


def test_sensor_drift_detected_no_drift():
    baseline = [10.0] * 20
    current = [10.0] * 20
    assert sensor_drift_detected(baseline, current) is False


def test_sensor_drift_detected_large_drift():
    baseline = [10.0] * 20
    current = [20.0] * 20
    assert sensor_drift_detected(baseline, current) is True


def test_sensor_drift_detected_empty_raises():
    with pytest.raises(ValueError):
        sensor_drift_detected([], [10.0])


def test_sensor_drift_detected_threshold_effect():
    baseline = [10.0] * 10
    current = [11.5] * 10  # 15% drift
    assert sensor_drift_detected(baseline, current, threshold=0.10) is True
    assert sensor_drift_detected(baseline, current, threshold=0.20) is False
