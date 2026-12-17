"""Extended tests for app.lighting_efficiency."""
from __future__ import annotations

import pytest

from app.lighting_efficiency import (
    LED_EFFICACY_LM_PER_W,
    annual_kwh,
    audit_space,
    luminous_efficacy,
    power_for_target_lux,
    upgrade_savings,
)


class TestLuminousEfficacy:
    def test_basic(self):
        assert luminous_efficacy(1300.0, 10.0) == pytest.approx(130.0)

    def test_led_efficacy(self):
        assert luminous_efficacy(130.0, 1.0) == pytest.approx(130.0)

    def test_zero_watts_raises(self):
        with pytest.raises(ValueError):
            luminous_efficacy(800.0, 0.0)

    def test_negative_lumens_raises(self):
        with pytest.raises(ValueError):
            luminous_efficacy(-100.0, 10.0)

    def test_zero_lumens_ok(self):
        assert luminous_efficacy(0.0, 10.0) == pytest.approx(0.0)


class TestPowerForTargetLux:
    def test_basic_office(self):
        watts = power_for_target_lux(
            area_m2=20.0,
            target_lux=500.0,
            maintenance_factor=0.8,
            utilisation_factor=0.7,
            efficacy_lm_per_w=LED_EFFICACY_LM_PER_W,
        )
        assert watts > 0.0

    def test_proportional_to_area(self):
        w1 = power_for_target_lux(10.0, 500.0, 0.8, 0.7)
        w2 = power_for_target_lux(20.0, 500.0, 0.8, 0.7)
        assert w2 == pytest.approx(w1 * 2.0, rel=1e-4)

    def test_zero_area_raises(self):
        with pytest.raises(ValueError):
            power_for_target_lux(0.0, 500.0, 0.8, 0.7)

    def test_zero_mf_raises(self):
        with pytest.raises(ValueError):
            power_for_target_lux(20.0, 500.0, 0.0, 0.7)


class TestAnnualKwh:
    def test_basic(self):
        result = annual_kwh(1000.0, 10.0)
        assert result == pytest.approx(1000.0 * 10.0 * 365.0 / 1000.0)

    def test_half_occupancy(self):
        full = annual_kwh(1000.0, 10.0, occupancy_fraction=1.0)
        half = annual_kwh(1000.0, 10.0, occupancy_fraction=0.5)
        assert half == pytest.approx(full * 0.5)

    def test_zero_watts(self):
        assert annual_kwh(0.0, 10.0) == pytest.approx(0.0)

    def test_invalid_occupancy_raises(self):
        with pytest.raises(ValueError):
            annual_kwh(1000.0, 10.0, occupancy_fraction=1.5)


class TestUpgradeSavings:
    def test_led_vs_incandescent(self):
        saved_kwh, payback = upgrade_savings(
            old_watts=1000.0,
            new_watts=200.0,
            daily_hours=8.0,
            energy_rate=0.20,
            capex=2000.0,
        )
        assert saved_kwh > 0.0
        assert payback > 0.0

    def test_no_saving_raises(self):
        with pytest.raises(ValueError):
            upgrade_savings(200.0, 200.0, 8.0, 0.20, 2000.0)

    def test_new_higher_than_old_raises(self):
        with pytest.raises(ValueError):
            upgrade_savings(200.0, 300.0, 8.0, 0.20, 2000.0)


class TestAuditSpace:
    def test_returns_result(self):
        result = audit_space(
            area_m2=50.0,
            installed_watts=2000.0,
            daily_hours=8.0,
        )
        assert result.installed_watts == 2000.0
        assert result.annual_kwh > 0.0

    def test_to_dict_complete(self):
        result = audit_space(50.0, 2000.0, 8.0)
        d = result.to_dict()
        assert "annual_kwh" in d
        assert "annual_cost" in d

    def test_upgrade_savings_populated_when_oversized(self):
        result = audit_space(10.0, 5000.0, 8.0)
        assert result.upgrade_savings_kwh is not None
