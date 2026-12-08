"""Extended tests for state_of_health_pct in app.battery."""

from __future__ import annotations

import pytest

from app.battery import state_of_health_pct


class TestStateOfHealthPct:
    def test_full_capacity_returns_100(self) -> None:
        assert state_of_health_pct(100.0, 100.0) == pytest.approx(100.0)

    def test_half_capacity_returns_50(self) -> None:
        assert state_of_health_pct(50.0, 100.0) == pytest.approx(50.0)

    def test_zero_current_capacity_returns_zero(self) -> None:
        assert state_of_health_pct(0.0, 100.0) == pytest.approx(0.0)

    def test_over_original_clamped_to_100(self) -> None:
        assert state_of_health_pct(110.0, 100.0) == pytest.approx(100.0)

    def test_negative_current_raises(self) -> None:
        with pytest.raises(ValueError):
            state_of_health_pct(-1.0, 100.0)

    def test_zero_original_raises(self) -> None:
        with pytest.raises(ValueError):
            state_of_health_pct(50.0, 0.0)

    def test_negative_original_raises(self) -> None:
        with pytest.raises(ValueError):
            state_of_health_pct(50.0, -100.0)

    @pytest.mark.parametrize(
        "current,original,expected_pct",
        [
            (90.0, 100.0, 90.0),
            (75.0, 100.0, 75.0),
            (8.0, 10.0, 80.0),
            (3.5, 7.0, 50.0),
        ],
    )
    def test_parametrized(
        self, current: float, original: float, expected_pct: float
    ) -> None:
        assert state_of_health_pct(current, original) == pytest.approx(
            expected_pct, rel=1e-4
        )
