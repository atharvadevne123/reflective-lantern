"""Extended tests for meter_aggregator module."""

from __future__ import annotations

import pytest

from app.meter_aggregator import (
    IntervalReading,
    aggregate_to_daily,
    aggregate_to_hourly,
    compute_load_factor,
    find_peak_interval,
    interpolate_missing,
)


def _reading(hour: int, minute: int, kwh: float) -> IntervalReading:
    return IntervalReading(timestamp_hour=hour, timestamp_minute=minute, kwh=kwh)


def test_interval_reading_valid() -> None:
    r = _reading(10, 30, 5.0)
    assert r.timestamp_hour == 10
    assert r.kwh == 5.0


def test_interval_reading_invalid_hour() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=24, timestamp_minute=0, kwh=1.0)


def test_interval_reading_invalid_minute() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=0, timestamp_minute=60, kwh=1.0)


def test_interval_reading_negative_kwh() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=0, timestamp_minute=0, kwh=-1.0)


def test_aggregate_to_hourly_basic() -> None:
    readings = [_reading(0, 0, 1.0), _reading(0, 30, 2.0), _reading(1, 0, 3.0)]
    result = aggregate_to_hourly(readings)
    assert result[0] == 3.0
    assert result[1] == 3.0


def test_aggregate_to_hourly_empty() -> None:
    result = aggregate_to_hourly([])
    assert result == {}


def test_aggregate_to_daily_basic() -> None:
    hourly = {0: 10.0, 1: 5.0, 2: 15.0}
    assert aggregate_to_daily(hourly) == 30.0


def test_aggregate_to_daily_empty() -> None:
    assert aggregate_to_daily({}) == 0.0


def test_compute_load_factor_basic() -> None:
    result = compute_load_factor(total_kwh=240.0, peak_kw=20.0, hours=24)
    assert result == pytest.approx(0.5)


def test_compute_load_factor_max_one() -> None:
    result = compute_load_factor(total_kwh=240.0, peak_kw=1.0, hours=24)
    assert result == 1.0


def test_compute_load_factor_zero_peak() -> None:
    with pytest.raises(ValueError):
        compute_load_factor(total_kwh=100.0, peak_kw=0.0)


def test_find_peak_interval_empty() -> None:
    assert find_peak_interval([]) is None


def test_find_peak_interval_basic() -> None:
    readings = [_reading(0, 0, 1.0), _reading(1, 0, 10.0), _reading(2, 0, 5.0)]
    peak = find_peak_interval(readings)
    assert peak is not None
    assert peak.kwh == 10.0


def test_interpolate_missing_no_gaps() -> None:
    hourly = {h: float(h) for h in range(24)}
    result = interpolate_missing(hourly, hours=24)
    assert len(result) == 24
    assert result[0] == 0.0


def test_interpolate_missing_single_gap() -> None:
    hourly = {0: 1.0, 2: 3.0}
    result = interpolate_missing(hourly, hours=3)
    assert result[1] == pytest.approx(2.0)


def test_interpolate_missing_empty() -> None:
    result = interpolate_missing({}, hours=5)
    assert all(v == 0.0 for v in result.values())
