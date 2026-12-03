"""Extended tests for fleet-mind app/maintenance_scheduler.py."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.maintenance_scheduler import (
    MaintenanceTask,
    MaintenanceWindow,
    days_until_due,
    next_service_date,
    overdue_tasks,
    schedule_tasks,
    utilisation_forecast,
)

TODAY = date(2026, 6, 15)


def _task(
    vehicle_id: str = "VH-01",
    task_type: str = "oil_change",
    due_offset_days: int = 7,
    priority: int = 1,
    estimated_hours: float = 1.0,
) -> MaintenanceTask:
    return MaintenanceTask(
        vehicle_id=vehicle_id,
        task_type=task_type,
        due_date=TODAY + timedelta(days=due_offset_days),
        priority=priority,
        estimated_hours=estimated_hours,
    )


def _window(capacity_hours: float = 8.0, offset_days: int = 0) -> MaintenanceWindow:
    start = TODAY + timedelta(days=offset_days)
    return MaintenanceWindow(
        start_date=start,
        end_date=start + timedelta(days=1),
        capacity_hours=capacity_hours,
    )


class TestNextServiceDateExtended:
    def test_zero_interval_same_day(self) -> None:
        d = date(2026, 1, 1)
        assert next_service_date(d, 0) == d

    def test_365_days(self) -> None:
        d = date(2026, 1, 1)
        assert next_service_date(d, 365) == date(2027, 1, 1)

    def test_crosses_month_boundary(self) -> None:
        d = date(2026, 1, 28)
        result = next_service_date(d, 7)
        assert result == date(2026, 2, 4)

    @pytest.mark.parametrize("interval", [1, 7, 30, 90, 365])
    def test_various_intervals_add_correctly(self, interval: int) -> None:
        d = date(2026, 6, 1)
        assert next_service_date(d, interval) == d + timedelta(days=interval)


class TestDaysUntilDueExtended:
    def test_due_today_is_zero(self) -> None:
        task = _task(due_offset_days=0)
        assert days_until_due(task, TODAY) == 0

    def test_due_in_future_positive(self) -> None:
        task = _task(due_offset_days=10)
        assert days_until_due(task, TODAY) == 10

    def test_overdue_negative(self) -> None:
        task = _task(due_offset_days=-5)
        assert days_until_due(task, TODAY) == -5

    def test_explicit_today(self) -> None:
        task = _task(due_offset_days=3)
        assert days_until_due(task, TODAY) == 3


class TestOverdueTasksExtended:
    def test_empty_list_returns_empty(self) -> None:
        assert overdue_tasks([], TODAY) == []

    def test_no_overdue_tasks(self) -> None:
        tasks = [_task(due_offset_days=1), _task(due_offset_days=5)]
        assert overdue_tasks(tasks, TODAY) == []

    def test_all_overdue(self) -> None:
        tasks = [_task(due_offset_days=-1), _task(due_offset_days=-10)]
        result = overdue_tasks(tasks, TODAY)
        assert len(result) == 2

    def test_due_today_not_overdue(self) -> None:
        task = _task(due_offset_days=0)
        result = overdue_tasks([task], TODAY)
        assert len(result) == 0

    def test_mixed_returns_only_overdue(self) -> None:
        tasks = [
            _task(due_offset_days=-3),
            _task(due_offset_days=0),
            _task(due_offset_days=5),
        ]
        result = overdue_tasks(tasks, TODAY)
        assert len(result) == 1


class TestScheduleTasksExtended:
    def test_empty_tasks(self) -> None:
        window = _window(capacity_hours=8.0)
        scheduled, deferred = schedule_tasks([], window)
        assert scheduled == []
        assert deferred == []

    def test_single_task_fits(self) -> None:
        window = _window(capacity_hours=8.0)
        task = _task(estimated_hours=2.0)
        scheduled, deferred = schedule_tasks([task], window)
        assert len(scheduled) == 1
        assert len(deferred) == 0

    def test_task_too_large_deferred(self) -> None:
        window = _window(capacity_hours=1.0)
        task = _task(estimated_hours=5.0)
        scheduled, deferred = schedule_tasks([task], window)
        assert len(scheduled) == 0
        assert len(deferred) == 1

    def test_high_priority_scheduled_first(self) -> None:
        window = _window(capacity_hours=3.0)
        low = _task(priority=1, estimated_hours=2.0)
        high = _task(priority=5, estimated_hours=2.0)
        scheduled, deferred = schedule_tasks([low, high], window)
        assert high in scheduled
        assert low in deferred

    def test_all_scheduled_when_capacity_sufficient(self) -> None:
        window = _window(capacity_hours=10.0)
        tasks = [_task(estimated_hours=1.0) for _ in range(5)]
        scheduled, deferred = schedule_tasks(tasks, window)
        assert len(scheduled) == 5
        assert len(deferred) == 0


class TestMaintenanceWindowExtended:
    def test_initial_scheduled_hours_zero(self) -> None:
        window = _window(capacity_hours=8.0)
        assert window.scheduled_hours == pytest.approx(0.0)

    def test_available_hours_full_at_start(self) -> None:
        window = _window(capacity_hours=8.0)
        assert window.available_hours == pytest.approx(8.0)

    def test_utilisation_zero_at_start(self) -> None:
        window = _window(capacity_hours=8.0)
        assert window.utilisation == pytest.approx(0.0)

    def test_utilisation_one_when_full(self) -> None:
        window = _window(capacity_hours=4.0)
        task = _task(estimated_hours=4.0)
        window.tasks.append(task)
        assert window.utilisation == pytest.approx(1.0)

    def test_zero_capacity_utilisation_zero(self) -> None:
        window = _window(capacity_hours=0.0)
        assert window.utilisation == pytest.approx(0.0)


class TestUtilisationForecastExtended:
    def test_empty_list(self) -> None:
        assert utilisation_forecast([]) == []

    def test_forecast_length_matches_windows(self) -> None:
        windows = [_window(8.0), _window(4.0), _window(2.0)]
        result = utilisation_forecast(windows)
        assert len(result) == 3

    def test_all_values_between_zero_and_one(self) -> None:
        windows = [_window(capacity_hours=float(c)) for c in [1, 4, 8]]
        for w in windows:
            w.tasks.append(_task(estimated_hours=1.0))
        for v in utilisation_forecast(windows):
            assert 0.0 <= v <= 1.0
