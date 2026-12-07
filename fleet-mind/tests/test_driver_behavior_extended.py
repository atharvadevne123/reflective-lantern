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


def _event(
    driver_id: str = "d1",
    event_type: str = "harsh_brake",
    severity: float = 0.5,
    speed_kmh: float = 80.0,
) -> DrivingEvent:
    return DrivingEvent(
        driver_id=driver_id, event_type=event_type, severity=severity, speed_kmh=speed_kmh
    )


class TestHarshEventRateExtended:
    def test_zero_total_km_returns_zero(self) -> None:
        events = [_event()]
        assert harsh_event_rate(events, 0.0) == pytest.approx(0.0)

    def test_no_harsh_events_returns_zero(self) -> None:
        events = [_event(event_type="speed")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(0.0)

    def test_all_harsh_events(self) -> None:
        events = [_event(event_type="harsh_brake") for _ in range(10)]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(10.0)

    def test_harsh_accel_counts(self) -> None:
        events = [_event(event_type="harsh_accel")]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(1.0)

    def test_harsh_corner_counts(self) -> None:
        events = [_event(event_type="harsh_corner")]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(1.0)

    def test_mixed_events_only_harsh_counted(self) -> None:
        events = [
            _event(event_type="harsh_brake"),
            _event(event_type="idle"),
            _event(event_type="harsh_accel"),
        ]
        rate = harsh_event_rate(events, 100.0)
        assert rate == pytest.approx(2.0)

    def test_negative_km_returns_zero(self) -> None:
        events = [_event()]
        assert harsh_event_rate(events, -1.0) == pytest.approx(0.0)


class TestSpeedingFractionExtended:
    def test_empty_events_returns_zero(self) -> None:
        assert speeding_fraction([], 100.0) == pytest.approx(0.0)

    def test_no_events_above_limit_returns_zero(self) -> None:
        events = [_event(speed_kmh=80.0), _event(speed_kmh=90.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.0)

    def test_all_events_above_limit(self) -> None:
        events = [_event(speed_kmh=120.0), _event(speed_kmh=130.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(1.0)

    def test_half_events_speeding(self) -> None:
        events = [_event(speed_kmh=120.0), _event(speed_kmh=80.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.5)

    def test_exactly_at_limit_not_speeding(self) -> None:
        events = [_event(speed_kmh=100.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.0)


class TestDriverScoreExtended:
    def test_zero_km_returns_hundred(self) -> None:
        assert driver_score([], 0.0) == pytest.approx(100.0)

    def test_no_events_safe_driver(self) -> None:
        assert driver_score([], 500.0) == pytest.approx(100.0)

    def test_score_clamped_at_zero(self) -> None:
        events = [_event(event_type="harsh_brake", speed_kmh=200.0) for _ in range(100)]
        score = driver_score(events, 1.0)
        assert score >= 0.0

    def test_score_at_most_hundred(self) -> None:
        events = [_event(event_type="idle")]
        score = driver_score(events, 1000.0)
        assert score <= 100.0

    def test_more_harsh_events_lower_score(self) -> None:
        few_events = [_event(event_type="harsh_brake")]
        many_events = [_event(event_type="harsh_brake") for _ in range(20)]
        assert driver_score(many_events, 100.0) < driver_score(few_events, 100.0)

    def test_speeding_reduces_score(self) -> None:
        no_speed = [_event(event_type="idle", speed_kmh=80.0) for _ in range(5)]
        speeding = [_event(event_type="idle", speed_kmh=130.0) for _ in range(5)]
        assert driver_score(speeding, 100.0) < driver_score(no_speed, 100.0)


class TestSeverityStatsExtended:
    def test_empty_events(self) -> None:
        stats = severity_stats([])
        assert stats["mean"] == pytest.approx(0.0)
        assert stats["std"] == pytest.approx(0.0)
        assert stats["max"] == pytest.approx(0.0)

    def test_single_event(self) -> None:
        events = [_event(severity=0.8)]
        stats = severity_stats(events)
        assert stats["mean"] == pytest.approx(0.8)
        assert stats["std"] == pytest.approx(0.0)
        assert stats["max"] == pytest.approx(0.8)

    def test_multiple_events_mean(self) -> None:
        events = [_event(severity=0.4), _event(severity=0.6)]
        stats = severity_stats(events)
        assert stats["mean"] == pytest.approx(0.5)

    def test_max_severity_correct(self) -> None:
        events = [_event(severity=0.2), _event(severity=0.9), _event(severity=0.5)]
        stats = severity_stats(events)
        assert stats["max"] == pytest.approx(0.9)

    def test_has_all_keys(self) -> None:
        stats = severity_stats([_event()])
        for key in ("mean", "std", "max"):
            assert key in stats


class TestRankDriversExtended:
    def test_empty_returns_empty(self) -> None:
        assert rank_drivers({}) == []

    def test_ranked_descending(self) -> None:
        scores = {"alice": 70.0, "bob": 90.0, "charlie": 50.0}
        ranked = rank_drivers(scores)
        values = [score for _, score in ranked]
        assert values == sorted(values, reverse=True)

    def test_first_is_safest(self) -> None:
        scores = {"alice": 70.0, "bob": 95.0}
        ranked = rank_drivers(scores)
        assert ranked[0][0] == "bob"

    def test_single_driver(self) -> None:
        ranked = rank_drivers({"solo": 80.0})
        assert len(ranked) == 1
        assert ranked[0] == ("solo", 80.0)

    def test_all_drivers_present(self) -> None:
        scores = {"a": 60.0, "b": 70.0, "c": 80.0}
        ranked = rank_drivers(scores)
        names = {name for name, _ in ranked}
        assert names == {"a", "b", "c"}
