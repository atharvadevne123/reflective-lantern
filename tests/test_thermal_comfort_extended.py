"""Extended tests for co2_comfort_index in app.thermal_comfort."""

from __future__ import annotations

import pytest

from app.thermal_comfort import co2_comfort_index


class TestCo2ComfortIndex:
    def test_low_co2_excellent(self) -> None:
        assert co2_comfort_index(400) == "excellent"

    def test_boundary_600_is_excellent(self) -> None:
        assert co2_comfort_index(600) == "excellent"

    def test_601_is_good(self) -> None:
        assert co2_comfort_index(601) == "good"

    def test_boundary_1000_is_good(self) -> None:
        assert co2_comfort_index(1000) == "good"

    def test_1001_is_acceptable(self) -> None:
        assert co2_comfort_index(1001) == "acceptable"

    def test_boundary_1500_is_acceptable(self) -> None:
        assert co2_comfort_index(1500) == "acceptable"

    def test_above_1500_is_poor(self) -> None:
        assert co2_comfort_index(1501) == "poor"

    def test_very_high_co2_poor(self) -> None:
        assert co2_comfort_index(5000) == "poor"

    def test_negative_co2_raises(self) -> None:
        with pytest.raises(ValueError):
            co2_comfort_index(-1)

    @pytest.mark.parametrize(
        "ppm,expected",
        [
            (350, "excellent"),
            (800, "good"),
            (1200, "acceptable"),
            (2000, "poor"),
        ],
    )
    def test_parametrized(self, ppm: float, expected: str) -> None:
        assert co2_comfort_index(ppm) == expected
