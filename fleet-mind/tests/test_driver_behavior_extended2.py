"""Extended tests for fleet-mind driver behavior analysis."""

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


def make_event(etype: str, speed: float = 60.0, severity: float = 1.0) -> DrivingEvent:
    return DrivingEvent(driver_id="d1", event_type=etype, severity=severity, speed_kmh=speed)


class TestHarshEventRate:
    def test_zero_km_returns_zero(self):
        events = [make_event("harsh_brake")]
        assert harsh_event_rate(events, 0.0) == 0.0

    def test_negative_km_returns_zero(self):
        events = [make_event("harsh_brake")]
        assert harsh_event_rate(events, -10.0) == 0.0

    def test_no_harsh_events_returns_zero(self):
        events = [make_event("normal"), make_event("idle")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(0.0)

    def test_counts_harsh_brake(self):
        events = [make_event("harsh_brake")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(1.0)

    def test_counts_harsh_accel(self):
        events = [make_event("harsh_accel")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(1.0)

    def test_counts_harsh_corner(self):
        events = [make_event("harsh_corner")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(1.0)

    def test_rate_per_100km(self):
        events = [make_event("harsh_brake")] * 2
        assert harsh_event_rate(events, 200.0) == pytest.approx(1.0)

    def test_ignores_non_harsh(self):
        events = [make_event("harsh_brake"), make_event("normal")]
        assert harsh_event_rate(events, 100.0) == pytest.approx(1.0)


class TestSpeedingFraction:
    def test_empty_events_returns_zero(self):
        assert speeding_fraction([], 100.0) == 0.0

    def test_all_under_limit_returns_zero(self):
        events = [make_event("normal", speed=80.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.0)

    def test_all_over_limit_returns_one(self):
        events = [make_event("normal", speed=120.0)] * 3
        assert speeding_fraction(events, 100.0) == pytest.approx(1.0)

    def test_half_speeding(self):
        events = [make_event("normal", speed=120.0), make_event("normal", speed=80.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.5)

    def test_exactly_at_limit_not_speeding(self):
        events = [make_event("normal", speed=100.0)]
        assert speeding_fraction(events, 100.0) == pytest.approx(0.0)


class TestDriverScore:
    def test_no_km_returns_100(self):
        result = driver_score([], 0.0)
        assert result == pytest.approx(100.0)

    def test_no_events_returns_100(self):
        result = driver_score([], 100.0)
        assert result == pytest.approx(100.0)

    def test_score_in_range_0_100(self):
        events = [make_event("harsh_brake", speed=120.0)]
        result = driver_score(events, 10.0, speed_limit_kmh=100.0)
        assert 0.0 <= result <= 100.0

    def test_many_harsh_events_low_score(self):
        events = [make_event("harsh_brake")] * 20
        result = driver_score(events, 10.0)
        assert result < 50.0

    def test_safe_driver_high_score(self):
        events = [make_event("normal", speed=50.0)]
        result = driver_score(events, 500.0, speed_limit_kmh=100.0)
        assert result > 90.0

    def test_clamped_at_zero(self):
        events = [make_event("harsh_brake")] * 100
        result = driver_score(events, 1.0)
        assert result >= 0.0

    @pytest.mark.parametrize("km", [10.0, 100.0, 500.0])
    def test_various_distances_in_range(self, km):
        events = [make_event("harsh_brake")] * 5
        result = driver_score(events, km)
        assert 0.0 <= result <= 100.0


class TestSeverityStats:
    def test_empty_returns_zeros(self):
        result = severity_stats([])
        assert result == {"mean": 0.0, "std": 0.0, "max": 0.0}

    def test_single_event(self):
        result = severity_stats([make_event("brake", severity=3.0)])
        assert result["mean"] == pytest.approx(3.0)
        assert result["std"] == pytest.approx(0.0)
        assert result["max"] == pytest.approx(3.0)

    def test_mean_calculated(self):
        events = [make_event("b", severity=1.0), make_event("b", severity=3.0)]
        result = severity_stats(events)
        assert result["mean"] == pytest.approx(2.0)

    def test_max_is_highest(self):
        events = [make_event("b", severity=1.0), make_event("b", severity=5.0)]
        result = severity_stats(events)
        assert result["max"] == pytest.approx(5.0)

    def test_std_nonzero_for_varying(self):
        events = [make_event("b", severity=1.0), make_event("b", severity=3.0)]
        result = severity_stats(events)
        assert result["std"] > 0.0


class TestRankDrivers:
    def test_empty_returns_empty(self):
        assert rank_drivers({}) == []

    def test_single_driver(self):
        result = rank_drivers({"d1": 85.0})
        assert result[0] == ("d1", 85.0)

    def test_ranked_descending(self):
        scores = {"d1": 70.0, "d2": 90.0, "d3": 50.0}
        result = rank_drivers(scores)
        ranked_scores = [s for _, s in result]
        assert ranked_scores == sorted(ranked_scores, reverse=True)

    def test_first_is_safest(self):
        scores = {"safe": 95.0, "risky": 40.0}
        result = rank_drivers(scores)
        assert result[0][0] == "safe"

    def test_last_is_riskiest(self):
        scores = {"safe": 95.0, "risky": 40.0}
        result = rank_drivers(scores)
        assert result[-1][0] == "risky"
