"""Extended tests for dr_event_duration_hours in app.demand_response."""

from __future__ import annotations

import pytest

from app.demand_response import DREvent, DREventType, dr_event_duration_hours


def _make_event(duration: float) -> DREvent:
    return DREvent(
        event_id="ev1",
        event_type=DREventType.EMERGENCY,
        start_hour=14,
        duration_hours=duration,
        target_reduction_kw=50.0,
        region="northeast",
    )


class TestDrEventDurationHours:
    def test_typical_two_hour_event(self) -> None:
        event = _make_event(2.0)
        assert dr_event_duration_hours(event) == pytest.approx(2.0)

    def test_fractional_duration(self) -> None:
        event = _make_event(0.5)
        assert dr_event_duration_hours(event) == pytest.approx(0.5)

    def test_zero_duration_clamped_to_zero(self) -> None:
        event = _make_event(0.0)
        assert dr_event_duration_hours(event) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "duration",
        [1.0, 2.5, 4.0, 8.0, 24.0],
    )
    def test_parametrized_various_durations(self, duration: float) -> None:
        event = _make_event(duration)
        assert dr_event_duration_hours(event) == pytest.approx(duration)

    def test_returns_float(self) -> None:
        event = _make_event(3.0)
        result = dr_event_duration_hours(event)
        assert isinstance(result, float)
