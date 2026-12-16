"""Extended tests for date_utils module."""
import pytest
from datetime import date, datetime
from app.date_utils import (
    days_between,
    is_leap_year,
    is_weekend,
    days_in_month,
    quarter_of_year,
    business_days_between,
    week_number,
    format_duration,
)


class TestDaysBetween:
    def test_basic(self):
        assert days_between(date(2024, 1, 1), date(2024, 1, 31)) == 30

    def test_same_day(self):
        assert days_between(date(2024, 6, 1), date(2024, 6, 1)) == 0

    def test_cross_month(self):
        assert days_between(date(2024, 1, 31), date(2024, 3, 1)) == 30


class TestIsLeapYear:
    def test_leap_year(self):
        assert is_leap_year(2024) is True

    def test_non_leap_year(self):
        assert is_leap_year(2023) is False

    def test_century_non_leap(self):
        assert is_leap_year(1900) is False

    def test_quadcentury_leap(self):
        assert is_leap_year(2000) is True


class TestIsWeekend:
    def test_sunday_is_weekend(self):
        assert is_weekend(date(2024, 1, 7)) is True

    def test_saturday_is_weekend(self):
        assert is_weekend(date(2024, 1, 6)) is True

    def test_monday_not_weekend(self):
        assert is_weekend(date(2024, 1, 8)) is False


class TestDaysInMonth:
    def test_january(self):
        assert days_in_month(2024, 1) == 31

    def test_february_leap(self):
        assert days_in_month(2024, 2) == 29

    def test_february_non_leap(self):
        assert days_in_month(2023, 2) == 28

    def test_april(self):
        assert days_in_month(2024, 4) == 30


class TestQuarterOfYear:
    def test_q1(self):
        assert quarter_of_year(date(2024, 2, 1)) == 1

    def test_q2(self):
        assert quarter_of_year(date(2024, 5, 1)) == 2

    def test_q3(self):
        assert quarter_of_year(date(2024, 9, 1)) == 3

    def test_q4(self):
        assert quarter_of_year(date(2024, 12, 1)) == 4


class TestBusinessDaysBetween:
    def test_one_week(self):
        assert business_days_between(datetime(2024, 1, 1), datetime(2024, 1, 7)) == 5

    def test_same_day(self):
        assert business_days_between(datetime(2024, 1, 1), datetime(2024, 1, 1)) == 0


class TestWeekNumber:
    def test_first_week(self):
        result = week_number(date(2024, 1, 7))
        assert result == 1

    def test_later_week(self):
        result = week_number(date(2024, 6, 1))
        assert 20 <= result <= 23


class TestFormatDuration:
    def test_hours_minutes_seconds(self):
        assert format_duration(3661) == "1h 1m 1s"

    def test_just_seconds(self):
        result = format_duration(45)
        assert "45s" in result

    def test_zero(self):
        result = format_duration(0)
        assert "0" in result
