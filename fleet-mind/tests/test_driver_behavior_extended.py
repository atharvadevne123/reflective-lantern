"""Extended tests for fleet-mind app/driver_behavior.py."""

from __future__ import annotations

import pytest

from app.driver_behavior import (
    DrivingEvent,
    driver_score,
    harsh_event_rate,
    rank_drivers,
    severity_stats,
    speeding_fraction,
)


def _make_event(
    event_type: str = "normal",
    severity: float = 1.0,
    speed_kmh: float = 90.0,
    driver_id: str = "D1",
) -> DrivingEvent:
    return DrivingEvent(
        driver_id=driver_id,
        event_type=event_type,
        severity=severity,
        speed_kmh=speed_kmh,
    )


class TestHarshEventRate:
    def test_zero_km_returns_zero(self) -> None:
        events = [_make_event("harsh_brake")]
        assert harsh_event_rate(events, 0.0) == pytest.approx(0.0)

    def test_no_harsh_events_zero(self) -> None:
        events = [_make_event("normal")] * 5
        assert harsh_event_rate(events, 100.0) == pytest.approx(0.0)

    def test_all_harsh_events(self) -> None:
        events = [_make_event("harsh_brake"), _make_event("harsh_accel")]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(2.0)

    def test_mixed_events(self) -> None:
        events = [_make_event("harsh_brake"), _make_event("normal"), _make_event("harsh_corner")]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(2.0)

    @pytest.mark.parametrize(
        "event_type",
        ["harsh_brake", "harsh_accel", "harsh_corner"],
    )
    def test_all_harsh_types_counted(self, event_type: str) -> None:
        events = [_make_event(event_type)]
        rate = harsh_event_rate(events, 100.0)
        assert rate > 0.0


class TestSpeedingFraction:
    def test_empty_events_zero(self) -> None:
        assert speeding_fraction([], 110.0) == pytest.approx(0.0)

    def test_all_under_limit_zero(self) -> None:
        events = [_make_event(speed_kmh=90.0)] * 5
        assert speeding_fraction(events, 110.0) == pytest.approx(0.0)

    def test_all_over_limit_one(self) -> None:
        events = [_make_event(speed_kmh=130.0)] * 5
        assert speeding_fraction(events, 110.0) == pytest.approx(1.0)

    def test_half_speeding(self) -> None:
        events = [_make_event(speed_kmh=130.0), _make_event(speed_kmh=90.0)]
        assert speeding_fraction(events, 110.0) == pytest.approx(0.5)

    def test_exact_limit_not_speeding(self) -> None:
        events = [_make_event(speed_kmh=110.0)]
        assert speeding_fraction(events, 110.0) == pytest.approx(0.0)


class TestDriverScore:
    def test_no_km_returns_hundred(self) -> None:
        assert driver_score([], 0.0) == pytest.approx(100.0)

    def test_perfect_driver_hundred(self) -> None:
        events = [_make_event("normal", speed_kmh=90.0)] * 10
        score = driver_score(events, 100.0)
        assert score == pytest.approx(100.0)

    def test_harsh_events_reduce_score(self) -> None:
        events = [_make_event("harsh_brake")] * 10
        score = driver_score(events, 100.0)
        assert score < 100.0

    def test_score_clamped_to_zero(self) -> None:
        events = [_make_event("harsh_brake", speed_kmh=200.0)] * 100
        score = driver_score(events, 1.0)
        assert score >= 0.0

    def test_score_clamped_to_hundred(self) -> None:
        score = driver_score([], 100.0)
        assert score <= 100.0

    def test_speeding_reduces_score(self) -> None:
        normal = driver_score([_make_event(speed_kmh=90.0)] * 10, 100.0)
        speeding = driver_score([_make_event(speed_kmh=130.0)] * 10, 100.0)
        assert speeding < normal


class TestSeverityStats:
    def test_empty_events_all_zero(self) -> None:
        result = severity_stats([])
        assert result["mean"] == 0.0
        assert result["std"] == 0.0
        assert result["max"] == 0.0

    def test_has_all_keys(self) -> None:
        events = [_make_event(severity=2.0)]
        result = severity_stats(events)
        assert "mean" in result
        assert "std" in result
        assert "max" in result

    def test_single_event_zero_std(self) -> None:
        events = [_make_event(severity=5.0)]
        result = severity_stats(events)
        assert result["std"] == pytest.approx(0.0)
        assert result["max"] == pytest.approx(5.0)

    def test_mean_correct(self) -> None:
        events = [_make_event(severity=2.0), _make_event(severity=4.0)]
        result = severity_stats(events)
        assert result["mean"] == pytest.approx(3.0)

    def test_max_correct(self) -> None:
        events = [_make_event(severity=1.0), _make_event(severity=5.0)]
        result = severity_stats(events)
        assert result["max"] == pytest.approx(5.0)


class TestRankDrivers:
    def test_empty_dict_empty_list(self) -> None:
        assert rank_drivers({}) == []

    def test_sorted_descending(self) -> None:
        scores = {"A": 70.0, "B": 90.0, "C": 50.0}
        result = rank_drivers(scores)
        values = [v for _, v in result]
        assert values == sorted(values, reverse=True)

    def test_top_driver_first(self) -> None:
        scores = {"A": 70.0, "B": 95.0}
        result = rank_drivers(scores)
        assert result[0][0] == "B"

    def test_length_preserved(self) -> None:
        scores = {"A": 80.0, "B": 70.0, "C": 60.0}
        assert len(rank_drivers(scores)) == 3
