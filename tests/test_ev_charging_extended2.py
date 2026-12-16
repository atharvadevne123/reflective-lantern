"""Extended tests (batch 2) for app.ev_charging."""
import pytest

from app.ev_charging import (
    ChargerLevel,
    charging_cost,
    charging_duration_hours,
    charging_efficiency_pct,
    co2_saved_vs_ice,
    energy_to_charge,
)


class TestEnergyToCharge:
    def test_full_soc_to_full_soc_raises_or_zero(self) -> None:
        # start == target → 0 or raises
        try:
            result = energy_to_charge(50.0, 50.0, 60.0)
            assert result == pytest.approx(0.0)
        except ValueError:
            pass

    def test_proportional_to_soc_delta(self) -> None:
        e1 = energy_to_charge(0.0, 50.0, 100.0)
        e2 = energy_to_charge(0.0, 100.0, 100.0)
        assert e2 == pytest.approx(2 * e1, rel=1e-3)

    def test_efficiency_increases_draw(self) -> None:
        e1 = energy_to_charge(0.0, 100.0, 100.0, charge_efficiency=0.9)
        e2 = energy_to_charge(0.0, 100.0, 100.0, charge_efficiency=1.0)
        assert e1 > e2


class TestChargingDurationHours:
    def test_known_charger_level(self) -> None:
        # Level 2 charger is 7.2 kW; 72 kWh / 7.2 kW = 10 hours
        result = charging_duration_hours(72.0, ChargerLevel.LEVEL_2)
        assert result == pytest.approx(10.0, rel=0.05)

    def test_higher_power_shorter_duration(self) -> None:
        d1 = charging_duration_hours(50.0, 7.0)
        d2 = charging_duration_hours(50.0, 14.0)
        assert d2 == pytest.approx(d1 / 2, rel=1e-3)

    def test_zero_energy_zero_duration(self) -> None:
        assert charging_duration_hours(0.0, 7.0) == pytest.approx(0.0)


class TestChargingCost:
    def test_no_connection_fee(self) -> None:
        # 10 kWh at $0.20/kWh = $2.00
        assert charging_cost(10.0, 0.20) == pytest.approx(2.0)

    def test_with_connection_fee(self) -> None:
        assert charging_cost(10.0, 0.20, 1.0) == pytest.approx(3.0)

    def test_proportional_to_energy(self) -> None:
        c1 = charging_cost(10.0, 0.15)
        c2 = charging_cost(20.0, 0.15)
        assert c2 == pytest.approx(2 * c1)

    def test_zero_energy_just_fee(self) -> None:
        assert charging_cost(0.0, 0.20, 2.0) == pytest.approx(2.0)


class TestCo2SavedVsIce:
    def test_positive_savings_typical(self) -> None:
        result = co2_saved_vs_ice(50.0)
        assert result > 0.0

    def test_zero_energy_zero_savings(self) -> None:
        result = co2_saved_vs_ice(0.0)
        assert result == pytest.approx(0.0)

    def test_proportional_to_energy(self) -> None:
        s1 = co2_saved_vs_ice(10.0)
        s2 = co2_saved_vs_ice(20.0)
        assert s2 == pytest.approx(2 * s1)


class TestChargingEfficiencyPct:
    def test_perfect_efficiency(self) -> None:
        assert charging_efficiency_pct(100.0, 100.0) == pytest.approx(100.0)

    def test_typical_loss(self) -> None:
        result = charging_efficiency_pct(90.0, 100.0)
        assert result == pytest.approx(90.0)

    def test_bounded_above(self) -> None:
        result = charging_efficiency_pct(95.0, 100.0)
        assert result <= 100.0
