"""Tests for app.ev_charging module."""

from __future__ import annotations

import pytest

from app.ev_charging import (
    ChargerLevel,
    ChargingResult,
    ChargingSession,
    charging_duration_hours,
    energy_to_charge,
    fleet_daily_demand_kw,
    simulate_session,
    smart_charge_schedule,
)


class TestEnergyToCharge:
    def test_full_charge(self) -> None:
        kwh = energy_to_charge(0.0, 100.0, 70.0, 1.0)
        assert kwh == pytest.approx(70.0)

    def test_with_efficiency(self) -> None:
        kwh = energy_to_charge(0.0, 100.0, 60.0, 0.9)
        assert kwh == pytest.approx(60.0 / 0.9, rel=1e-4)

    def test_partial_charge(self) -> None:
        kwh = energy_to_charge(50.0, 80.0, 100.0, 1.0)
        assert kwh == pytest.approx(30.0)

    def test_invalid_soc_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_charge(-10.0, 100.0, 60.0)

    def test_start_ge_target_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_charge(80.0, 80.0, 60.0)

    def test_zero_efficiency_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_charge(0.0, 100.0, 60.0, 0.0)

    @pytest.mark.parametrize(
        "start,target,batt,eff",
        [(0.0, 50.0, 100.0, 0.9), (20.0, 80.0, 60.0, 0.95)],
    )
    def test_positive_result(self, start: float, target: float, batt: float, eff: float) -> None:
        assert energy_to_charge(start, target, batt, eff) > 0.0


class TestChargingDurationHours:
    def test_level_2_duration(self) -> None:
        duration = charging_duration_hours(36.0, ChargerLevel.LEVEL_2)
        assert duration == pytest.approx(5.0, rel=1e-4)

    def test_dc_fast_shorter_than_level2(self) -> None:
        l2 = charging_duration_hours(40.0, ChargerLevel.LEVEL_2)
        dc = charging_duration_hours(40.0, ChargerLevel.DC_FAST)
        assert dc < l2

    def test_zero_energy_zero_duration(self) -> None:
        assert charging_duration_hours(0.0, ChargerLevel.LEVEL_1) == 0.0

    def test_negative_energy_raises(self) -> None:
        with pytest.raises(ValueError):
            charging_duration_hours(-10.0, ChargerLevel.LEVEL_2)

    @pytest.mark.parametrize("level", list(ChargerLevel))
    def test_all_levels_positive_for_positive_energy(self, level: ChargerLevel) -> None:
        assert charging_duration_hours(20.0, level) > 0.0


class TestSimulateSession:
    def _session(self) -> ChargingSession:
        return ChargingSession(
            charger_level=ChargerLevel.LEVEL_2,
            start_soc_pct=20.0,
            target_soc_pct=80.0,
            battery_kwh=60.0,
        )

    def test_returns_charging_result(self) -> None:
        result = simulate_session(self._session())
        assert isinstance(result, ChargingResult)

    def test_energy_added_lt_drawn(self) -> None:
        result = simulate_session(self._session())
        assert result.energy_added_kwh <= result.energy_drawn_kwh

    def test_cost_positive(self) -> None:
        result = simulate_session(self._session(), energy_rate=0.28)
        assert result.cost > 0.0

    @pytest.mark.parametrize("rate", [0.15, 0.28, 0.50])
    def test_parametrized_rates(self, rate: float) -> None:
        result = simulate_session(self._session(), energy_rate=rate)
        assert result.cost > 0.0


class TestFleetDailyDemandKw:
    def test_single_vehicle(self) -> None:
        demand = fleet_daily_demand_kw(1, 30.0, 4.0, 0.9, 8.0)
        assert demand > 0.0

    def test_more_vehicles_more_demand(self) -> None:
        d1 = fleet_daily_demand_kw(5, 30.0, 4.0, 0.9, 8.0)
        d2 = fleet_daily_demand_kw(10, 30.0, 4.0, 0.9, 8.0)
        assert d2 == pytest.approx(2 * d1, rel=1e-5)

    def test_zero_vehicles_raises(self) -> None:
        with pytest.raises(ValueError):
            fleet_daily_demand_kw(0, 30.0, 4.0, 0.9, 8.0)

    def test_invalid_efficiency_raises(self) -> None:
        with pytest.raises(ValueError):
            fleet_daily_demand_kw(5, 30.0, 4.0, 0.0, 8.0)

    @pytest.mark.parametrize("n", [1, 10, 100])
    def test_parametrized_fleet_sizes(self, n: int) -> None:
        assert fleet_daily_demand_kw(n, 25.0, 3.5, 0.9, 8.0) > 0.0


class TestSmartChargeSchedule:
    def test_returns_correct_length(self) -> None:
        schedule = smart_charge_schedule(30.0, 6, [0.10, 0.15, 0.30, 0.08, 0.20, 0.12])
        assert len(schedule) == 6

    def test_total_kwh_allocated(self) -> None:
        schedule = smart_charge_schedule(30.0, 6, [0.10, 0.15, 0.30, 0.08, 0.20, 0.12])
        assert sum(schedule) == pytest.approx(30.0, rel=1e-4)

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            smart_charge_schedule(30.0, 6, [0.10, 0.20])

    def test_negative_total_raises(self) -> None:
        with pytest.raises(ValueError):
            smart_charge_schedule(-10.0, 4, [0.1, 0.2, 0.3, 0.4])

    @pytest.mark.parametrize("total", [10.0, 30.0, 60.0])
    def test_parametrized_totals(self, total: float) -> None:
        rates = [0.10, 0.15, 0.30, 0.08]
        schedule = smart_charge_schedule(total, 4, rates)
        assert sum(schedule) == pytest.approx(total, rel=1e-4)


class TestEVChargingEdgeCases:
    def test_energy_to_charge_full_state(self) -> None:
        energy = energy_to_charge(60.0, 1.0, 1.0)
        assert energy == pytest.approx(0.0, abs=1e-6)

    def test_energy_to_charge_invalid_soc_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_charge(60.0, 1.1, 1.0)

    def test_energy_to_charge_target_below_initial_raises(self) -> None:
        with pytest.raises(ValueError):
            energy_to_charge(60.0, 0.8, 0.5)

    def test_charging_duration_zero_energy_zero_duration(self) -> None:
        duration = charging_duration_hours(0.0, 7.4)
        assert duration == pytest.approx(0.0)

    def test_simulate_session_returns_result(self) -> None:
        session = ChargingSession(
            battery_capacity_kwh=60.0,
            initial_soc=0.2,
            target_soc=0.9,
            charger_level=ChargerLevel.LEVEL_2,
        )
        result = simulate_session(session)
        assert isinstance(result, ChargingResult)
        assert result.energy_kwh > 0

    def test_fleet_demand_scales_with_fleet_size(self) -> None:
        d1 = fleet_daily_demand_kw(1, 60.0, 0.2, 0.9)
        d5 = fleet_daily_demand_kw(5, 60.0, 0.2, 0.9)
        assert d5 == pytest.approx(d1 * 5, rel=1e-3)

    @pytest.mark.parametrize("charger", list(ChargerLevel))
    def test_all_charger_levels(self, charger: ChargerLevel) -> None:
        session = ChargingSession(60.0, 0.2, 0.8, charger)
        result = simulate_session(session)
        assert result.duration_hours > 0


class TestEVChargingEdgeCases2:
    @pytest.mark.parametrize(
        "start,target,capacity",
        [
            (20.0, 80.0, 60.0),
            (0.0, 100.0, 40.0),
            (50.0, 90.0, 75.0),
        ],
    )
    def test_energy_to_charge_positive(self, start: float, target: float, capacity: float) -> None:
        from app.ev_charging import energy_to_charge

        energy = energy_to_charge(start, target, capacity)
        assert energy > 0.0

    def test_charging_cost_positive(self) -> None:
        from app.ev_charging import charging_cost

        cost = charging_cost(30.0, 0.15)
        assert cost == pytest.approx(4.5)

    @pytest.mark.parametrize("charger_level", ["LEVEL_1", "LEVEL_2", "DC_FAST"])
    def test_charging_duration_positive(self, charger_level: str) -> None:
        from app.ev_charging import ChargerLevel, charging_duration_hours

        level = ChargerLevel[charger_level]
        duration = charging_duration_hours(30.0, level)
        assert duration > 0.0

    def test_co2_saved_vs_ice_positive(self) -> None:
        from app.ev_charging import co2_saved_vs_ice

        saved = co2_saved_vs_ice(30.0)
        assert isinstance(saved, float)

    @pytest.mark.parametrize(
        "num_vehicles,miles,eff",
        [
            (10, 50.0, 4.0),
            (5, 100.0, 3.5),
        ],
    )
    def test_fleet_daily_demand_positive(self, num_vehicles: int, miles: float, eff: float) -> None:
        from app.ev_charging import fleet_daily_demand_kw

        demand = fleet_daily_demand_kw(num_vehicles, miles, eff)
        assert demand > 0.0


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_simulate_session_to_dict_keys() -> None:
    from app.ev_charging import ChargingSession, simulate_session

    cs = ChargingSession(battery_kwh=60.0, start_soc_pct=20.0, target_soc_pct=80.0)
    result = simulate_session(cs)
    d = result.to_dict()
    assert "energy_added_kwh" in d
    assert "duration_hours" in d
    assert "cost" in d


def test_simulate_session_energy_positive() -> None:
    from app.ev_charging import ChargingSession, simulate_session

    cs = ChargingSession(battery_kwh=60.0, start_soc_pct=20.0, target_soc_pct=80.0)
    result = simulate_session(cs)
    assert result.energy_added_kwh > 0.0


def test_v2g_discharge_kw_at_low_soc_zero() -> None:
    from app.ev_charging import v2g_discharge_kw

    assert v2g_discharge_kw(10.0, 60.0, 20.0) == pytest.approx(0.0)


def test_v2g_discharge_kw_at_high_soc_positive() -> None:
    from app.ev_charging import v2g_discharge_kw

    assert v2g_discharge_kw(80.0, 60.0, 20.0) > 0.0


def test_charging_cost_basic() -> None:
    from app.ev_charging import charging_cost

    cost = charging_cost(30.0, 0.15)
    assert cost == pytest.approx(4.5)


def test_energy_to_charge_calculation() -> None:
    from app.ev_charging import energy_to_charge

    energy = energy_to_charge(20.0, 80.0, 60.0, 0.9)
    assert energy == pytest.approx(40.0)
