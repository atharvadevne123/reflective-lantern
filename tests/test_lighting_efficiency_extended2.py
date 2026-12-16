"""Extended tests (batch 2) for app.lighting_efficiency."""
import pytest

from app.lighting_efficiency import (
    annual_kwh,
    luminous_efficacy,
    power_for_target_lux,
    upgrade_savings,
)


class TestLuminousEfficacy:
    def test_known_value(self) -> None:
        # 1300 lm / 10 W = 130 lm/W
        assert luminous_efficacy(1300.0, 10.0) == pytest.approx(130.0)

    def test_proportional_to_lumens(self) -> None:
        e1 = luminous_efficacy(1000.0, 10.0)
        e2 = luminous_efficacy(2000.0, 10.0)
        assert e2 == pytest.approx(2 * e1)

    def test_zero_watts_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            luminous_efficacy(1000.0, 0.0)


class TestAnnualKwh:
    def test_known_value(self) -> None:
        # 1000 W * 8 h/day * 365 / 1000 = 2920 kWh
        assert annual_kwh(1000.0, 8.0) == pytest.approx(2920.0)

    def test_proportional_to_hours(self) -> None:
        a1 = annual_kwh(500.0, 4.0)
        a2 = annual_kwh(500.0, 8.0)
        assert a2 == pytest.approx(2 * a1)

    def test_proportional_to_watts(self) -> None:
        a1 = annual_kwh(500.0, 8.0)
        a2 = annual_kwh(1000.0, 8.0)
        assert a2 == pytest.approx(2 * a1)

    def test_occupancy_fraction_reduces_consumption(self) -> None:
        a1 = annual_kwh(500.0, 8.0, 1.0)
        a2 = annual_kwh(500.0, 8.0, 0.5)
        assert a2 == pytest.approx(a1 / 2)


class TestUpgradeSavings:
    def test_no_upgrade_raises(self) -> None:
        with pytest.raises(ValueError):
            upgrade_savings(500.0, 500.0, 8.0, 0.15, 0.0)

    def test_lower_wattage_positive_savings(self) -> None:
        savings, payback = upgrade_savings(500.0, 200.0, 8.0, 0.15, 1000.0)
        assert savings > 0.0

    def test_payback_proportional_to_capex(self) -> None:
        _, p1 = upgrade_savings(500.0, 200.0, 8.0, 0.15, 1000.0)
        _, p2 = upgrade_savings(500.0, 200.0, 8.0, 0.15, 2000.0)
        assert p2 == pytest.approx(2 * p1, rel=1e-3)


class TestPowerForTargetLux:
    def test_proportional_to_area(self) -> None:
        p1 = power_for_target_lux(50.0, 500.0, 0.8, 0.6)
        p2 = power_for_target_lux(100.0, 500.0, 0.8, 0.6)
        assert p2 == pytest.approx(2 * p1)

    def test_proportional_to_lux(self) -> None:
        p1 = power_for_target_lux(50.0, 300.0, 0.8, 0.6)
        p2 = power_for_target_lux(50.0, 600.0, 0.8, 0.6)
        assert p2 == pytest.approx(2 * p1)
