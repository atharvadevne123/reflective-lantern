"""Extended tests for app/date_utils.py – format_duration, is_leap_year, quarter_of_year, days_in_month."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.date_utils import (
    days_between,
    days_in_month,
    format_duration,
    is_business_hour,
    is_leap_year,
    is_weekend,
    quarter_of_year,
    round_to_hour,
    start_of_day,
    week_of_year,
)


class TestFormatDuration:
    def test_zero_seconds(self) -> None:
        result = format_duration(0)
        assert "0" in result

    def test_one_minute(self) -> None:
        result = format_duration(60)
        assert "1" in result or "minute" in result.lower() or "min" in result.lower()

    def test_one_hour(self) -> None:
        result = format_duration(3600)
        assert "1" in result or "hour" in result.lower() or "h" in result.lower()

    def test_returns_string(self) -> None:
        assert isinstance(format_duration(120), str)


class TestIsLeapYear:
    @pytest.mark.parametrize("year", [2000, 2004, 2008, 2400])
    def test_leap_years(self, year: int) -> None:
        assert is_leap_year(year) is True

    @pytest.mark.parametrize("year", [1900, 2001, 2003, 2100])
    def test_non_leap_years(self, year: int) -> None:
        assert is_leap_year(year) is False


class TestDaysInMonth:
    @pytest.mark.parametrize(
        "year,month,expected",
        [
            (2024, 1, 31),
            (2024, 2, 29),  # leap year
            (2023, 2, 28),  # non-leap
            (2024, 4, 30),
            (2024, 12, 31),
        ],
    )
    def test_days_in_month(self, year: int, month: int, expected: int) -> None:
        assert days_in_month(year, month) == expected


class TestQuarterOfYear:
    @pytest.mark.parametrize(
        "month,expected_q",
        [
            (1, 1), (2, 1), (3, 1),
            (4, 2), (5, 2), (6, 2),
            (7, 3), (8, 3), (9, 3),
            (10, 4), (11, 4), (12, 4),
        ],
    )
    def test_quarters(self, month: int, expected_q: int) -> None:
        dt = datetime(2024, month, 1, tzinfo=timezone.utc)
        assert quarter_of_year(dt) == expected_q


class TestIsWeekend:
    def test_saturday_is_weekend(self) -> None:
        # 2024-12-14 is a Saturday
        dt = datetime(2024, 12, 14, tzinfo=timezone.utc)
        assert is_weekend(dt) is True

    def test_sunday_is_weekend(self) -> None:
        # 2024-12-15 is a Sunday
        dt = datetime(2024, 12, 15, tzinfo=timezone.utc)
        assert is_weekend(dt) is True

    def test_monday_is_weekday(self) -> None:
        # 2024-12-16 is a Monday
        dt = datetime(2024, 12, 16, tzinfo=timezone.utc)
        assert is_weekend(dt) is False


class TestIsBusinessHour:
    def test_weekday_9am_is_business(self) -> None:
        dt = datetime(2024, 12, 16, 9, 0, tzinfo=timezone.utc)  # Monday 9am
        assert is_business_hour(dt) is True

    def test_weekend_is_not_business(self) -> None:
        dt = datetime(2024, 12, 14, 10, 0, tzinfo=timezone.utc)  # Saturday 10am
        assert is_business_hour(dt) is False


class TestStartOfDay:
    def test_midnight(self) -> None:
        dt = datetime(2024, 6, 15, 14, 30, 45, tzinfo=timezone.utc)
        result = start_of_day(dt)
        assert result.hour == 0
        assert result.minute == 0
        assert result.second == 0

    def test_date_preserved(self) -> None:
        dt = datetime(2024, 6, 15, 23, 59, tzinfo=timezone.utc)
        result = start_of_day(dt)
        assert result.year == 2024
        assert result.month == 6
        assert result.day == 15


class TestDaysBetween:
    def test_same_day(self) -> None:
        dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        assert days_between(dt, dt) == 0

    def test_one_day(self) -> None:
        a = datetime(2024, 1, 1, tzinfo=timezone.utc)
        b = datetime(2024, 1, 2, tzinfo=timezone.utc)
        assert days_between(a, b) == 1

    def test_one_year(self) -> None:
        a = datetime(2024, 1, 1, tzinfo=timezone.utc)
        b = datetime(2025, 1, 1, tzinfo=timezone.utc)
        assert days_between(a, b) == 366  # 2024 is a leap year
