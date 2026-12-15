"""Extended tests for battery functions: state_of_health_pct, cycles_to_degrade, usable_capacity."""

from __future__ import annotations

import pytest

from app.battery import (
    cycles_to_degrade,
    round_trip_losses_kwh,
    state_of_health_pct,
    usable_capacity_kwh,
)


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
    def test_parametrized(self, current: float, original: float, expected_pct: float) -> None:
        assert state_of_health_pct(current, original) == pytest.approx(expected_pct, rel=1e-4)


class TestCyclesToDegrade:
    def test_returns_positive_integer(self) -> None:
        result = cycles_to_degrade(100.0, 0.8, 0.0002)
        assert isinstance(result, int)
        assert result > 0

    def test_target_at_one_returns_zero(self) -> None:
        assert cycles_to_degrade(100.0, 1.0, 0.0002) == 0

    def test_invalid_target_raises(self) -> None:
        with pytest.raises(ValueError):
            cycles_to_degrade(100.0, 0.0, 0.0002)

    def test_negative_degradation_raises(self) -> None:
        with pytest.raises(ValueError):
            cycles_to_degrade(100.0, 0.8, -0.0001)

    @pytest.mark.parametrize(
        "target_fraction",
        [0.6, 0.7, 0.8, 0.9],
    )
    def test_lower_target_means_more_cycles(self, target_fraction: float) -> None:
        cycles_high = cycles_to_degrade(100.0, 0.5, 0.0002)
        cycles_low = cycles_to_degrade(100.0, target_fraction, 0.0002)
        assert cycles_high >= cycles_low


class TestRoundTripLosses:
    def test_perfect_efficiency_zero_loss(self) -> None:
        assert round_trip_losses_kwh(100.0, 1.0) == pytest.approx(0.0)

    def test_half_efficiency_half_lost(self) -> None:
        assert round_trip_losses_kwh(100.0, 0.5) == pytest.approx(50.0)

    def test_zero_charged_zero_loss(self) -> None:
        assert round_trip_losses_kwh(0.0, 0.9) == pytest.approx(0.0)


class TestUsableCapacity:
    def test_full_dod_gives_full_capacity(self) -> None:
        assert usable_capacity_kwh(100.0, 1.0) == pytest.approx(100.0)

    def test_half_dod_gives_half_capacity(self) -> None:
        assert usable_capacity_kwh(100.0, 0.5) == pytest.approx(50.0)

    def test_zero_dod_gives_zero(self) -> None:
        assert usable_capacity_kwh(100.0, 0.0) == pytest.approx(0.0)
