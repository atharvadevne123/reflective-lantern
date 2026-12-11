"""Extended tests for ops-vision app/forecasting.py (batch 5)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from app.forecasting import ForecastPoint, IncidentRateBuffer


class TestForecastPoint:
    def _make_point(self) -> ForecastPoint:
        return ForecastPoint(
            timestamp=datetime(2026, 1, 1, 12, 0),
            value=5.0,
            lower_bound=3.0,
            upper_bound=7.0,
        )

    def test_to_dict_has_all_keys(self) -> None:
        point = self._make_point()
        result = point.to_dict()
        for key in ("timestamp", "value", "lower_bound", "upper_bound"):
            assert key in result

    def test_to_dict_timestamp_is_string(self) -> None:
        result = self._make_point().to_dict()
        assert isinstance(result["timestamp"], str)

    def test_to_dict_value_correct(self) -> None:
        result = self._make_point().to_dict()
        assert result["value"] == pytest.approx(5.0)

    def test_to_dict_bounds_correct(self) -> None:
        result = self._make_point().to_dict()
        assert result["lower_bound"] == pytest.approx(3.0)
        assert result["upper_bound"] == pytest.approx(7.0)


class TestIncidentRateBuffer:
    def _make_buffer(self, window_hours: int = 24) -> IncidentRateBuffer:
        return IncidentRateBuffer(window_hours=window_hours)

    def test_initial_empty(self) -> None:
        buf = self._make_buffer()
        assert len(buf.counts) == 0

    def test_record_adds_count(self) -> None:
        buf = self._make_buffer()
        buf.record(datetime(2026, 1, 1, 0, 0), 3)
        assert len(buf.counts) == 1

    def test_old_counts_pruned(self) -> None:
        buf = self._make_buffer(window_hours=2)
        t0 = datetime(2026, 1, 1, 0, 0)
        buf.record(t0, 1)
        buf.record(t0 + timedelta(hours=5), 2)
        assert len(buf.counts) == 1

    def test_counts_within_window_retained(self) -> None:
        buf = self._make_buffer(window_hours=24)
        t0 = datetime(2026, 1, 1, 0, 0)
        for i in range(5):
            buf.record(t0 + timedelta(hours=i), i)
        assert len(buf.counts) == 5

    def test_as_array_empty(self) -> None:
        buf = self._make_buffer()
        arr = buf.as_array()
        assert isinstance(arr, np.ndarray)
        assert len(arr) == 0

    def test_as_array_values(self) -> None:
        buf = self._make_buffer()
        t0 = datetime(2026, 1, 1)
        buf.record(t0, 3)
        buf.record(t0 + timedelta(hours=1), 7)
        arr = buf.as_array()
        assert len(arr) == 2
        assert 3.0 in arr
        assert 7.0 in arr

    def test_as_array_ordered_by_timestamp(self) -> None:
        buf = self._make_buffer()
        t0 = datetime(2026, 1, 1)
        buf.record(t0 + timedelta(hours=2), 20)
        buf.record(t0, 10)
        buf.record(t0 + timedelta(hours=1), 15)
        arr = buf.as_array()
        assert arr.tolist() == [10.0, 15.0, 20.0]

    def test_get_counts_since_filters(self) -> None:
        buf = self._make_buffer()
        t0 = datetime(2026, 1, 1)
        buf.record(t0, 1)
        buf.record(t0 + timedelta(hours=2), 2)
        result = buf.get_counts_since(t0 + timedelta(hours=1))
        assert len(result) == 1
        assert result[0][1] == 2

    def test_get_counts_since_includes_cutoff(self) -> None:
        buf = self._make_buffer()
        t0 = datetime(2026, 1, 1)
        buf.record(t0, 5)
        result = buf.get_counts_since(t0)
        assert len(result) == 1

    @pytest.mark.parametrize("count", [0, 1, 100])
    def test_various_counts_recorded(self, count: int) -> None:
        buf = self._make_buffer()
        buf.record(datetime(2026, 1, 1), count)
        arr = buf.as_array()
        assert arr[0] == float(count)
