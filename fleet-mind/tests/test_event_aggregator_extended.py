"""Extended tests for fleet-mind app/event_aggregator.py."""

from __future__ import annotations

from datetime import date

import pytest

from app.event_aggregator import (
    FleetEvent,
    count_by_severity,
    count_by_type,
    critical_event_rate,
    daily_event_counts,
    events_in_window,
    events_per_vehicle,
)

D1 = date(2024, 1, 10)
D2 = date(2024, 1, 15)
D3 = date(2024, 2, 1)


def _event(
    vehicle_id: str = "V1",
    event_type: str = "fault",
    severity: str = "warning",
    occurred_on: date = D1,
    value: float = 0.0,
) -> FleetEvent:
    return FleetEvent(
        vehicle_id=vehicle_id,
        event_type=event_type,
        severity=severity,
        occurred_on=occurred_on,
        value=value,
    )


class TestCountByTypeExtended:
    def test_empty_returns_empty(self) -> None:
        assert count_by_type([]) == {}

    def test_single_event(self) -> None:
        events = [_event(event_type="fault")]
        assert count_by_type(events) == {"fault": 1}

    def test_multiple_types(self) -> None:
        events = [_event(event_type="fault"), _event(event_type="fault"), _event(event_type="idle")]
        result = count_by_type(events)
        assert result["fault"] == 2
        assert result["idle"] == 1

    def test_returns_dict(self) -> None:
        assert isinstance(count_by_type([]), dict)


class TestCountBySeverityExtended:
    def test_empty_returns_empty(self) -> None:
        assert count_by_severity([]) == {}

    def test_all_same_severity(self) -> None:
        events = [_event(severity="critical") for _ in range(3)]
        result = count_by_severity(events)
        assert result == {"critical": 3}

    def test_mixed_severity(self) -> None:
        events = [
            _event(severity="critical"),
            _event(severity="warning"),
            _event(severity="critical"),
        ]
        result = count_by_severity(events)
        assert result["critical"] == 2
        assert result["warning"] == 1


class TestEventsPerVehicleExtended:
    def test_empty_returns_empty(self) -> None:
        assert events_per_vehicle([]) == {}

    def test_single_vehicle(self) -> None:
        events = [_event(vehicle_id="V1"), _event(vehicle_id="V1")]
        result = events_per_vehicle(events)
        assert result == {"V1": 2}

    def test_multiple_vehicles(self) -> None:
        events = [_event(vehicle_id="V1"), _event(vehicle_id="V2"), _event(vehicle_id="V1")]
        result = events_per_vehicle(events)
        assert result["V1"] == 2
        assert result["V2"] == 1


class TestEventsInWindowExtended:
    def test_empty_list(self) -> None:
        assert events_in_window([], D1, D2) == []

    def test_all_in_window(self) -> None:
        events = [_event(occurred_on=D1), _event(occurred_on=D2)]
        result = events_in_window(events, D1, D2)
        assert len(result) == 2

    def test_excludes_outside_window(self) -> None:
        events = [_event(occurred_on=D1), _event(occurred_on=D3)]
        result = events_in_window(events, D1, D2)
        assert len(result) == 1

    def test_inclusive_boundaries(self) -> None:
        events = [_event(occurred_on=D1), _event(occurred_on=D2)]
        result = events_in_window(events, D1, D2)
        assert len(result) == 2

    def test_no_events_in_window(self) -> None:
        events = [_event(occurred_on=D3)]
        result = events_in_window(events, D1, D2)
        assert result == []


class TestCriticalEventRateExtended:
    def test_empty_returns_zero(self) -> None:
        assert critical_event_rate([]) == pytest.approx(0.0)

    def test_all_critical_returns_one(self) -> None:
        events = [_event(severity="critical") for _ in range(5)]
        assert critical_event_rate(events) == pytest.approx(1.0)

    def test_no_critical_returns_zero(self) -> None:
        events = [_event(severity="warning") for _ in range(5)]
        assert critical_event_rate(events) == pytest.approx(0.0)

    def test_half_critical(self) -> None:
        events = [_event(severity="critical"), _event(severity="warning")]
        assert critical_event_rate(events) == pytest.approx(0.5)


class TestDailyEventCountsExtended:
    def test_empty_returns_empty(self) -> None:
        assert daily_event_counts([]) == {}

    def test_single_day(self) -> None:
        events = [_event(occurred_on=D1), _event(occurred_on=D1)]
        result = daily_event_counts(events)
        assert result[D1.isoformat()] == 2

    def test_multiple_days(self) -> None:
        events = [_event(occurred_on=D1), _event(occurred_on=D2)]
        result = daily_event_counts(events)
        assert result[D1.isoformat()] == 1
        assert result[D2.isoformat()] == 1

    def test_keys_are_iso_strings(self) -> None:
        events = [_event(occurred_on=D1)]
        result = daily_event_counts(events)
        assert D1.isoformat() in result
