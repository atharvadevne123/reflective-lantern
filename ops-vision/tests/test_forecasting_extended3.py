"""Extended tests for ops-vision app/forecasting.py (batch 3)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.forecasting import ForecastPoint, IncidentRateBuffer


class TestForecastPointExtended:
    def _make_point(self, **kwargs) -> ForecastPoint:
        defaults = {
            "timestamp": datetime(2024, 1, 1, 12, 0),
            "value": 2.5,
            "lower_bound": 1.0,
            "upper_bound": 4.0,
        }
        defaults.update(kwargs)
        return ForecastPoint(**defaults)

    def test_to_dict_has_all_keys(self) -> None:
        p = self._make_point()
        d = p.to_dict()
        for key in ("timestamp", "value", "lower_bound", "upper_bound"):
            assert key in d

    def test_to_dict_timestamp_is_iso_string(self) -> None:
        p = self._make_point()
        d = p.to_dict()
        assert isinstance(d["timestamp"], str)
        datetime.fromisoformat(d["timestamp"])

    def test_to_dict_value_matches(self) -> None:
        p = self._make_point(value=3.14)
        assert p.to_dict()["value"] == pytest.approx(3.14)

    def test_lower_bound_stored_correctly(self) -> None:
        p = self._make_point(lower_bound=0.5)
        assert p.lower_bound == pytest.approx(0.5)

    def test_upper_bound_stored_correctly(self) -> None:
        p = self._make_point(upper_bound=10.0)
        assert p.upper_bound == pytest.approx(10.0)


class TestIncidentRateBufferExtended:
    def _now(self) -> datetime:
        return datetime(2024, 6, 1, 0, 0)

    def test_new_buffer_empty(self) -> None:
        buf = IncidentRateBuffer()
        assert len(buf) == 0

    def test_record_increases_length(self) -> None:
        buf = IncidentRateBuffer()
        buf.record(self._now(), 5)
        assert len(buf) == 1

    def test_as_array_empty_buffer(self) -> None:
        buf = IncidentRateBuffer()
        arr = buf.as_array()
        assert len(arr) == 0

    def test_as_array_ordered_by_time(self) -> None:
        buf = IncidentRateBuffer()
        t0 = self._now()
        buf.record(t0 + timedelta(hours=2), 3)
        buf.record(t0, 1)
        buf.record(t0 + timedelta(hours=1), 2)
        arr = buf.as_array()
        assert list(arr) == [1.0, 2.0, 3.0]

    def test_window_prunes_old_entries(self) -> None:
        buf = IncidentRateBuffer(window_hours=5)
        t0 = self._now()
        for i in range(10):
            buf.record(t0 + timedelta(hours=i), i)
        assert len(buf) <= 6

    def test_reset_clears_all(self) -> None:
        buf = IncidentRateBuffer()
        buf.record(self._now(), 1)
        buf.reset()
        assert len(buf) == 0

    def test_last_timestamp_none_when_empty(self) -> None:
        buf = IncidentRateBuffer()
        assert buf.last_timestamp is None

    def test_last_timestamp_returns_max(self) -> None:
        buf = IncidentRateBuffer()
        t0 = self._now()
        buf.record(t0, 1)
        buf.record(t0 + timedelta(hours=3), 2)
        buf.record(t0 + timedelta(hours=1), 3)
        assert buf.last_timestamp == t0 + timedelta(hours=3)

    def test_get_counts_since_filters_correctly(self) -> None:
        buf = IncidentRateBuffer()
        t0 = self._now()
        for i in range(5):
            buf.record(t0 + timedelta(hours=i), i + 1)
        cutoff = t0 + timedelta(hours=2)
        result = buf.get_counts_since(cutoff)
        assert all(t >= cutoff for t, _ in result)

    def test_get_counts_since_sorted_ascending(self) -> None:
        buf = IncidentRateBuffer()
        t0 = self._now()
        for i in range(5):
            buf.record(t0 + timedelta(hours=i), i)
        result = buf.get_counts_since(t0)
        timestamps = [t for t, _ in result]
        assert timestamps == sorted(timestamps)

    def test_len_matches_counts(self) -> None:
        buf = IncidentRateBuffer()
        t0 = self._now()
        for i in range(7):
            buf.record(t0 + timedelta(hours=i), i)
        assert len(buf) == 7

    def test_repr_contains_len(self) -> None:
        buf = IncidentRateBuffer()
        buf.record(self._now(), 1)
        assert "1" in repr(buf)

    @pytest.mark.parametrize("window", [1, 24, 168])
    def test_various_window_sizes(self, window: int) -> None:
        buf = IncidentRateBuffer(window_hours=window)
        assert buf.window_hours == window
