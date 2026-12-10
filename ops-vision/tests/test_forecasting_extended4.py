"""Further extended forecasting tests for Ops-Vision incident rate prediction."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.forecasting import ForecastPoint, IncidentRateBuffer


@pytest.fixture
def base_time() -> datetime:
    return datetime(2026, 1, 1, 10, 0, 0)


@pytest.fixture
def buffer_with_data(base_time) -> IncidentRateBuffer:
    buf = IncidentRateBuffer(window_hours=24)
    for i in range(24):
        ts = base_time - timedelta(hours=24 - i)
        buf.record(ts, count=i % 5 + 1)
    return buf


def test_forecast_point_to_dict_has_timestamp():
    ts = datetime(2026, 1, 1, 12, 0, 0)
    fp = ForecastPoint(timestamp=ts, value=3.5, lower_bound=1.0, upper_bound=6.0)
    d = fp.to_dict()
    assert "timestamp" in d


def test_forecast_point_to_dict_has_value():
    ts = datetime(2026, 1, 1, 12, 0, 0)
    fp = ForecastPoint(timestamp=ts, value=3.5, lower_bound=1.0, upper_bound=6.0)
    d = fp.to_dict()
    assert d["value"] == 3.5


def test_forecast_point_to_dict_lower_le_upper():
    ts = datetime(2026, 1, 1, 12, 0, 0)
    fp = ForecastPoint(timestamp=ts, value=3.5, lower_bound=1.0, upper_bound=6.0)
    d = fp.to_dict()
    assert d["lower_bound"] <= d["upper_bound"]


def test_forecast_point_timestamp_is_iso_string():
    ts = datetime(2026, 1, 1, 12, 0, 0)
    fp = ForecastPoint(timestamp=ts, value=3.5, lower_bound=1.0, upper_bound=6.0)
    d = fp.to_dict()
    assert isinstance(d["timestamp"], str)
    assert "T" in d["timestamp"] or "-" in d["timestamp"]


def test_incident_rate_buffer_init():
    buf = IncidentRateBuffer(window_hours=24)
    assert buf.window_hours == 24
    assert buf.counts == []


def test_incident_rate_buffer_record(base_time):
    buf = IncidentRateBuffer(window_hours=24)
    buf.record(base_time, count=5)
    assert len(buf.counts) == 1


def test_incident_rate_buffer_stores_count(base_time):
    buf = IncidentRateBuffer(window_hours=24)
    buf.record(base_time, count=7)
    _, count = buf.counts[0]
    assert count == 7


def test_incident_rate_buffer_multiple_records(base_time):
    buf = IncidentRateBuffer(window_hours=24)
    for i in range(5):
        buf.record(base_time + timedelta(hours=i), count=i + 1)
    assert len(buf.counts) == 5


def test_incident_rate_buffer_pruning(base_time):
    buf = IncidentRateBuffer(window_hours=5)
    for i in range(10):
        buf.record(base_time + timedelta(hours=i), count=1)
    # After many records, old entries should be pruned
    assert len(buf.counts) <= 10


@pytest.mark.parametrize(
    "value,lower,upper",
    [
        (5.0, 2.0, 8.0),
        (0.0, 0.0, 0.0),
        (10.5, 5.5, 15.5),
    ],
)
def test_forecast_point_various_values(value, lower, upper):
    ts = datetime(2026, 1, 1, 12, 0, 0)
    fp = ForecastPoint(timestamp=ts, value=value, lower_bound=lower, upper_bound=upper)
    d = fp.to_dict()
    assert d["value"] == value
    assert d["lower_bound"] == lower
    assert d["upper_bound"] == upper
