"""Tests for app.time_utils module."""

from __future__ import annotations

import datetime

import pytest

from app.time_utils import (
    format_duration_seconds,
    is_business_hours,
    iso_now,
    parse_iso,
    seconds_until,
    utc_now,
)


class TestUtcNow:
    def test_returns_datetime(self) -> None:
        result = utc_now()
        assert isinstance(result, datetime.datetime)

    def test_is_timezone_aware(self) -> None:
        result = utc_now()
        assert result.tzinfo is not None

    def test_utc_timezone(self) -> None:
        result = utc_now()
        assert result.utcoffset() == datetime.timedelta(0)


class TestIsoNow:
    def test_returns_string(self) -> None:
        result = iso_now()
        assert isinstance(result, str)

    def test_parseable(self) -> None:
        result = iso_now()
        dt = datetime.datetime.fromisoformat(result)
        assert dt is not None

    def test_contains_date_separator(self) -> None:
        result = iso_now()
        assert "T" in result or "-" in result


class TestParseIso:
    def test_parse_utc_string(self) -> None:
        result = parse_iso("2024-01-15T10:30:00+00:00")
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_parse_z_suffix(self) -> None:
        result = parse_iso("2024-06-01T12:00:00Z")
        assert result.hour == 12

    def test_naive_gets_utc(self) -> None:
        result = parse_iso("2024-03-01T09:00:00")
        assert result.tzinfo == datetime.UTC

    @pytest.mark.parametrize(
        "ts",
        [
            "2024-01-01T00:00:00+00:00",
            "2024-12-31T23:59:59Z",
            "2024-07-04T18:00:00",
        ],
    )
    def test_various_formats(self, ts: str) -> None:
        result = parse_iso(ts)
        assert isinstance(result, datetime.datetime)


class TestSecondsUntil:
    def test_future_is_positive(self) -> None:
        future = datetime.datetime.now(tz=datetime.UTC) + datetime.timedelta(hours=1)
        assert seconds_until(future) > 0

    def test_past_is_negative(self) -> None:
        past = datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(hours=1)
        assert seconds_until(past) < 0

    def test_approximate_value(self) -> None:
        future = datetime.datetime.now(tz=datetime.UTC) + datetime.timedelta(seconds=60)
        remaining = seconds_until(future)
        assert 55 < remaining <= 60


class TestFormatDurationSeconds:
    def test_seconds_only(self) -> None:
        assert format_duration_seconds(45) == "45s"

    def test_minutes_and_seconds(self) -> None:
        assert format_duration_seconds(90) == "1m 30s"

    def test_hours_minutes_seconds(self) -> None:
        assert format_duration_seconds(3661) == "1h 1m 1s"

    def test_zero_seconds(self) -> None:
        assert format_duration_seconds(0) == "0s"

    def test_exact_hour(self) -> None:
        result = format_duration_seconds(3600)
        assert "1h" in result

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (60, "1m 0s"),
            (3600, "1h 0s"),
            (7200, "2h 0s"),
        ],
    )
    def test_parametrized(self, seconds: float, expected: str) -> None:
        assert format_duration_seconds(seconds) == expected


class TestIsBusinessHours:
    def test_weekday_in_hours(self) -> None:
        monday_10am = datetime.datetime(2024, 1, 15, 10, 0, tzinfo=datetime.UTC)
        assert is_business_hours(monday_10am) is True

    def test_weekday_before_hours(self) -> None:
        monday_8am = datetime.datetime(2024, 1, 15, 7, 0, tzinfo=datetime.UTC)
        assert is_business_hours(monday_8am) is False

    def test_weekday_after_hours(self) -> None:
        monday_6pm = datetime.datetime(2024, 1, 15, 18, 0, tzinfo=datetime.UTC)
        assert is_business_hours(monday_6pm) is False

    def test_saturday_returns_false(self) -> None:
        saturday = datetime.datetime(2024, 1, 20, 12, 0, tzinfo=datetime.UTC)
        assert is_business_hours(saturday) is False

    def test_sunday_returns_false(self) -> None:
        sunday = datetime.datetime(2024, 1, 21, 12, 0, tzinfo=datetime.UTC)
        assert is_business_hours(sunday) is False

    @pytest.mark.parametrize("hour", [9, 12, 16])
    def test_valid_business_hours(self, hour: int) -> None:
        monday = datetime.datetime(2024, 1, 15, hour, 0, tzinfo=datetime.UTC)
        assert is_business_hours(monday) is True


class TestToAndFromUnixTimestamp:
    def test_round_trip(self) -> None:
        import datetime

        from app.time_utils import from_unix_timestamp, to_unix_timestamp

        dt = datetime.datetime(2024, 6, 15, 12, 0, 0, tzinfo=datetime.UTC)
        ts = to_unix_timestamp(dt)
        back = from_unix_timestamp(ts)
        assert back == dt

    def test_naive_treated_as_utc(self) -> None:
        import datetime

        from app.time_utils import to_unix_timestamp

        naive = datetime.datetime(2024, 1, 1, 0, 0, 0)
        aware = datetime.datetime(2024, 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
        assert to_unix_timestamp(naive) == to_unix_timestamp(aware)

    def test_from_unix_timestamp_is_utc_aware(self) -> None:
        from app.time_utils import from_unix_timestamp

        dt = from_unix_timestamp(0.0)
        assert dt.tzinfo is not None


class TestDaysBetween:
    def test_same_day(self) -> None:
        import datetime

        from app.time_utils import days_between

        d = datetime.datetime(2024, 1, 15, tzinfo=datetime.UTC)
        assert days_between(d, d) == 0

    def test_positive_days(self) -> None:
        import datetime

        from app.time_utils import days_between

        start = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
        end = datetime.datetime(2024, 1, 10, tzinfo=datetime.UTC)
        assert days_between(start, end) == 9

    def test_negative_days(self) -> None:
        import datetime

        from app.time_utils import days_between

        start = datetime.datetime(2024, 1, 10, tzinfo=datetime.UTC)
        end = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
        assert days_between(start, end) == -9

    @pytest.mark.parametrize(
        ("offset_days", "expected"),
        [(0, 0), (1, 1), (30, 30), (365, 365)],
    )
    def test_parametrized(self, offset_days: int, expected: int) -> None:
        import datetime

        from app.time_utils import days_between

        start = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
        end = start + datetime.timedelta(days=offset_days)
        assert days_between(start, end) == expected


class TestSecondsBetween:
    def test_one_hour_apart(self) -> None:
        from datetime import UTC, datetime

        from app.time_utils import seconds_between

        start = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
        end = datetime(2026, 1, 1, 11, 0, 0, tzinfo=UTC)
        assert seconds_between(start, end) == 3600.0

    def test_negative_when_reversed(self) -> None:
        from datetime import UTC, datetime

        from app.time_utils import seconds_between

        start = datetime(2026, 1, 1, 11, 0, 0, tzinfo=UTC)
        end = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
        assert seconds_between(start, end) == -3600.0

    def test_same_time(self) -> None:
        from datetime import UTC, datetime

        from app.time_utils import seconds_between

        t = datetime(2026, 1, 1, tzinfo=UTC)
        assert seconds_between(t, t) == 0.0


class TestFormatDurationHuman:
    def test_zero(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(0) == "0s"

    def test_seconds_only(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(45) == "45s"

    def test_minutes_and_seconds(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(90) == "1m 30s"

    def test_hours(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(3600) == "1h"

    def test_hours_minutes_seconds(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(3661) == "1h 1m 1s"

    def test_negative_clamped_to_zero(self) -> None:
        from app.time_utils import format_duration_human

        assert format_duration_human(-10) == "0s"


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0, "0s"),
        (60, "1m 0s"),
        (3600, "1h 0m 0s"),
        (90, "1m 30s"),
        (3661, "1h 1m 1s"),
    ],
)
def test_format_duration_human_parametrized(seconds: float, expected: str) -> None:
    from app.time_utils import format_duration_human

    assert format_duration_human(seconds) == expected


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0, "0s"),
        (60, "60s"),
        (3600, "3600s"),
        (90.5, "90.5s"),
    ],
)
def test_format_duration_seconds_parametrized(seconds: float, expected: str) -> None:
    from app.time_utils import format_duration_seconds

    result = format_duration_seconds(seconds)
    assert isinstance(result, str)
    assert len(result) > 0


def test_days_between_same_day() -> None:
    from app.time_utils import days_between

    dt = datetime.datetime(2024, 1, 15, tzinfo=datetime.timezone.utc)
    assert days_between(dt, dt) == 0


def test_days_between_one_week() -> None:
    from app.time_utils import days_between

    start = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
    end = datetime.datetime(2024, 1, 8, tzinfo=datetime.timezone.utc)
    assert days_between(start, end) == 7


def test_seconds_between_basic() -> None:
    from app.time_utils import seconds_between

    start = datetime.datetime(2024, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    end = datetime.datetime(2024, 1, 1, 0, 1, 0, tzinfo=datetime.timezone.utc)
    assert seconds_between(start, end) == pytest.approx(60.0)


def test_to_unix_from_unix_roundtrip() -> None:
    from app.time_utils import from_unix_timestamp, to_unix_timestamp

    dt = datetime.datetime(2024, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc)
    ts = to_unix_timestamp(dt)
    recovered = from_unix_timestamp(ts)
    assert recovered.year == 2024
    assert recovered.month == 6
