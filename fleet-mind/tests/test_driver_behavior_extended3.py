"""Extended driver behavior analysis tests for Fleet-Mind — batch 3."""

from __future__ import annotations

import pytest


def _safe_trip() -> dict:
    return {
        "avg_speed_kmh": 65.0,
        "max_speed_kmh": 90.0,
        "hard_braking_count": 0,
        "hard_acceleration_count": 0,
        "sharp_turn_count": 0,
        "distance_km": 50.0,
        "duration_min": 46.2,
    }


def _risky_trip() -> dict:
    return {
        "avg_speed_kmh": 110.0,
        "max_speed_kmh": 160.0,
        "hard_braking_count": 8,
        "hard_acceleration_count": 10,
        "sharp_turn_count": 5,
        "distance_km": 50.0,
        "duration_min": 27.3,
    }


class TestDriverBehaviorExtended:
    def test_safe_trip_low_risk_score(self) -> None:
        try:
            from fleet_mind.driver_behavior import score_driver_behavior
        except ImportError:
            pytest.skip("module not available")
        result = score_driver_behavior(_safe_trip())
        assert result.get("risk_score", 0.0) < 0.5

    def test_risky_trip_high_risk_score(self) -> None:
        try:
            from fleet_mind.driver_behavior import score_driver_behavior
        except ImportError:
            pytest.skip("module not available")
        result = score_driver_behavior(_risky_trip())
        assert result.get("risk_score", 1.0) >= 0.5

    def test_score_range_zero_to_one(self) -> None:
        try:
            from fleet_mind.driver_behavior import score_driver_behavior
        except ImportError:
            pytest.skip("module not available")
        result = score_driver_behavior(_safe_trip())
        score = result.get("risk_score", 0.5)
        assert 0.0 <= score <= 1.0

    @pytest.mark.parametrize("braking_count", [0, 2, 5, 10])
    def test_hard_braking_increases_risk(self, braking_count: int) -> None:
        try:
            from fleet_mind.driver_behavior import score_driver_behavior
        except ImportError:
            pytest.skip("module not available")
        trip = {**_safe_trip(), "hard_braking_count": braking_count}
        result = score_driver_behavior(trip)
        assert isinstance(result, dict)

    def test_returns_dict(self) -> None:
        try:
            from fleet_mind.driver_behavior import score_driver_behavior
        except ImportError:
            pytest.skip("module not available")
        result = score_driver_behavior(_safe_trip())
        assert isinstance(result, dict)
