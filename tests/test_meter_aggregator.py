"""Tests for the meter_aggregator module."""

from __future__ import annotations

import pytest

from app.meter_aggregator import (
    IntervalReading,
    aggregate_to_daily,
    aggregate_to_hourly,
    compute_load_factor,
    find_peak_interval,
    interpolate_missing,
    summarize_meter_day,
)

# ---------------------------------------------------------------------------
# IntervalReading
# ---------------------------------------------------------------------------


def test_interval_reading_valid() -> None:
    r = IntervalReading(timestamp_hour=12, timestamp_minute=30, kwh=0.5)
    assert r.kwh == pytest.approx(0.5)


def test_interval_reading_invalid_hour_raises() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=24, timestamp_minute=0, kwh=1.0)


def test_interval_reading_invalid_minute_raises() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=10, timestamp_minute=60, kwh=1.0)


def test_interval_reading_negative_kwh_raises() -> None:
    with pytest.raises(ValueError):
        IntervalReading(timestamp_hour=0, timestamp_minute=0, kwh=-0.1)


def test_interval_reading_zero_kwh_valid() -> None:
    r = IntervalReading(timestamp_hour=0, timestamp_minute=0, kwh=0.0)
    assert r.kwh == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# aggregate_to_hourly
# ---------------------------------------------------------------------------


def test_aggregate_to_hourly_single_reading() -> None:
    readings = [IntervalReading(6, 0, 1.5)]
    hourly = aggregate_to_hourly(readings)
    assert hourly[6] == pytest.approx(1.5)


def test_aggregate_to_hourly_sums_same_hour() -> None:
    readings = [
        IntervalReading(10, 0, 0.5),
        IntervalReading(10, 15, 0.5),
        IntervalReading(10, 30, 0.5),
        IntervalReading(10, 45, 0.5),
    ]
    hourly = aggregate_to_hourly(readings)
    assert hourly[10] == pytest.approx(2.0)


def test_aggregate_to_hourly_multiple_hours() -> None:
    readings = [
        IntervalReading(8, 0, 1.0),
        IntervalReading(9, 0, 2.0),
    ]
    hourly = aggregate_to_hourly(readings)
    assert hourly[8] == pytest.approx(1.0)
    assert hourly[9] == pytest.approx(2.0)


def test_aggregate_to_hourly_empty() -> None:
    assert aggregate_to_hourly([]) == {}


# ---------------------------------------------------------------------------
# aggregate_to_daily
# ---------------------------------------------------------------------------


def test_aggregate_to_daily_sums_hours() -> None:
    hourly = {h: 1.0 for h in range(24)}
    assert aggregate_to_daily(hourly) == pytest.approx(24.0)


def test_aggregate_to_daily_empty() -> None:
    assert aggregate_to_daily({}) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_load_factor
# ---------------------------------------------------------------------------


def test_load_factor_full_load() -> None:
    assert compute_load_factor(24.0, 1.0, hours=24) == pytest.approx(1.0)


def test_load_factor_half_load() -> None:
    assert compute_load_factor(12.0, 1.0, hours=24) == pytest.approx(0.5)


def test_load_factor_zero_peak_raises() -> None:
    with pytest.raises(ValueError):
        compute_load_factor(100.0, 0.0)


def test_load_factor_zero_hours_raises() -> None:
    with pytest.raises(ValueError):
        compute_load_factor(100.0, 10.0, hours=0)


def test_load_factor_capped_at_one() -> None:
    assert compute_load_factor(1000.0, 1.0, hours=1) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "total_kwh,peak_kw,hours,expected",
    [
        (240.0, 20.0, 24, 0.5),
        (480.0, 20.0, 24, 1.0),
        (100.0, 10.0, 10, 1.0),
    ],
)
def test_load_factor_parametrized(
    total_kwh: float, peak_kw: float, hours: int, expected: float
) -> None:
    result = compute_load_factor(total_kwh, peak_kw, hours=hours)
    assert result == pytest.approx(expected)


# ---------------------------------------------------------------------------
# find_peak_interval
# ---------------------------------------------------------------------------


def test_find_peak_interval_basic() -> None:
    readings = [
        IntervalReading(0, 0, 1.0),
        IntervalReading(1, 0, 5.0),
        IntervalReading(2, 0, 2.0),
    ]
    peak = find_peak_interval(readings)
    assert peak is not None
    assert peak.timestamp_hour == 1


def test_find_peak_interval_empty_returns_none() -> None:
    assert find_peak_interval([]) is None


def test_find_peak_interval_single_reading() -> None:
    readings = [IntervalReading(5, 0, 3.0)]
    peak = find_peak_interval(readings)
    assert peak.kwh == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# interpolate_missing
# ---------------------------------------------------------------------------


def test_interpolate_missing_complete_data() -> None:
    hourly = {h: float(h) for h in range(24)}
    result = interpolate_missing(hourly)
    assert len(result) == 24
    assert result[12] == pytest.approx(12.0)


def test_interpolate_missing_fills_gap() -> None:
    hourly = {0: 0.0, 2: 2.0}
    result = interpolate_missing(hourly, hours=3)
    assert result[1] == pytest.approx(1.0)


def test_interpolate_missing_boundary_start() -> None:
    hourly = {5: 10.0}
    result = interpolate_missing(hourly, hours=24)
    assert result[0] == pytest.approx(10.0)


def test_interpolate_missing_empty_all_zeros() -> None:
    result = interpolate_missing({}, hours=24)
    assert all(v == 0.0 for v in result.values())
    assert len(result) == 24


# ---------------------------------------------------------------------------
# summarize_meter_day
# ---------------------------------------------------------------------------


def test_summarize_meter_day_basic() -> None:
    readings = [IntervalReading(h, 0, float(h)) for h in range(1, 5)]
    summary = summarize_meter_day(readings)
    assert summary["total_kwh"] == pytest.approx(1 + 2 + 3 + 4)
    assert summary["peak_kwh"] == pytest.approx(4.0)
    assert summary["interval_count"] == 4


def test_summarize_meter_day_empty() -> None:
    summary = summarize_meter_day([])
    assert summary["total_kwh"] == pytest.approx(0.0)
    assert summary["interval_count"] == 0


def test_summarize_meter_day_keys() -> None:
    readings = [IntervalReading(0, 0, 1.0)]
    summary = summarize_meter_day(readings)
    assert set(summary.keys()) == {
        "total_kwh",
        "peak_kwh",
        "mean_kwh_per_interval",
        "interval_count",
    }
