"""Extended tests (batch 2) for app.battery – BatterySpec and dispatch helpers."""

from __future__ import annotations

import pytest

from app.battery import (
    BatterySpec,
    break_even_cycles,
    demand_charge_saving,
    required_capacity_kwh,
    round_trip_losses_kwh,
    usable_capacity_kwh,
)


class TestBatterySpec:
    def test_valid_spec_created(self) -> None:
        spec = BatterySpec(capacity_kwh=10.0, max_charge_kw=5.0, max_discharge_kw=5.0)
        assert spec.capacity_kwh == 10.0

    def test_usable_kwh_respects_dod(self) -> None:
        spec = BatterySpec(capacity_kwh=100.0, max_charge_kw=10.0, max_discharge_kw=10.0,
                           max_depth_of_discharge=0.8)
        assert spec.usable_kwh == pytest.approx(80.0)

    def test_zero_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            BatterySpec(capacity_kwh=0.0, max_charge_kw=5.0, max_discharge_kw=5.0)

    def test_negative_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            BatterySpec(capacity_kwh=-10.0, max_charge_kw=5.0, max_discharge_kw=5.0)

    def test_zero_charge_power_raises(self) -> None:
        with pytest.raises(ValueError):
            BatterySpec(capacity_kwh=10.0, max_charge_kw=0.0, max_discharge_kw=5.0)

    def test_efficiency_above_one_raises(self) -> None:
        with pytest.raises(ValueError):
            BatterySpec(capacity_kwh=10.0, max_charge_kw=5.0, max_discharge_kw=5.0,
                        round_trip_efficiency=1.1)

    def test_efficiency_at_exactly_one_allowed(self) -> None:
        spec = BatterySpec(capacity_kwh=10.0, max_charge_kw=5.0, max_discharge_kw=5.0,
                           round_trip_efficiency=1.0)
        assert spec.round_trip_efficiency == 1.0


class TestRequiredCapacityKwh:
    def test_flat_load_returns_zero(self) -> None:
        load = [5.0] * 24
        assert required_capacity_kwh(load, target_peak_kw=5.0) == pytest.approx(0.0)

    def test_all_above_target_returns_positive(self) -> None:
        load = [10.0] * 24
        result = required_capacity_kwh(load, target_peak_kw=5.0)
        assert result > 0.0

    def test_empty_load_returns_zero(self) -> None:
        assert required_capacity_kwh([], target_peak_kw=5.0) == pytest.approx(0.0)

    @pytest.mark.parametrize("target,expected_gt", [
        (8.0, 0.0),
        (5.0, 0.0),
    ])
    def test_target_above_max_load_returns_zero(
        self, target: float, expected_gt: float
    ) -> None:
        load = [4.0, 5.0, 6.0, 7.0]
        result = required_capacity_kwh(load, target_peak_kw=target)
        assert result >= expected_gt


class TestRoundTripLossesKwh:
    def test_perfect_efficiency_no_loss(self) -> None:
        assert round_trip_losses_kwh(100.0, 1.0) == pytest.approx(0.0)

    def test_90_pct_efficiency_10_pct_loss(self) -> None:
        assert round_trip_losses_kwh(100.0, 0.9) == pytest.approx(10.0)

    def test_zero_charged_zero_loss(self) -> None:
        assert round_trip_losses_kwh(0.0, 0.9) == pytest.approx(0.0)

    @pytest.mark.parametrize("charged,eff,expected_loss", [
        (200.0, 0.8, 40.0),
        (50.0, 0.95, 2.5),
    ])
    def test_parametrized(
        self, charged: float, eff: float, expected_loss: float
    ) -> None:
        assert round_trip_losses_kwh(charged, eff) == pytest.approx(expected_loss)


class TestBreakEvenCycles:
    def test_basic_break_even(self) -> None:
        assert break_even_cycles(1000.0, 10.0) == pytest.approx(100.0)

    def test_zero_saving_returns_inf(self) -> None:
        assert break_even_cycles(1000.0, 0.0) == float("inf")

    def test_proportional_to_capex(self) -> None:
        cycles_low = break_even_cycles(500.0, 10.0)
        cycles_high = break_even_cycles(1000.0, 10.0)
        assert cycles_high == pytest.approx(2 * cycles_low)


class TestUsableCapacityKwh:
    def test_full_dod_returns_nominal(self) -> None:
        assert usable_capacity_kwh(100.0, 1.0) == pytest.approx(100.0)

    def test_80_pct_dod(self) -> None:
        assert usable_capacity_kwh(100.0, 0.8) == pytest.approx(80.0)

    @pytest.mark.parametrize("cap,dod,expected", [
        (50.0, 0.9, 45.0),
        (10.0, 0.5, 5.0),
    ])
    def test_parametrized(self, cap: float, dod: float, expected: float) -> None:
        assert usable_capacity_kwh(cap, dod) == pytest.approx(expected)
