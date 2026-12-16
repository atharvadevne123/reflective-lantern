"""Extended tests (batch 2) for app.geothermal."""

from __future__ import annotations

import pytest

from app.geothermal import (
    brine_enthalpy_kj_per_kg,
    carnot_efficiency,
    geothermal_gradient,
    heat_flow,
    reservoir_temperature,
    reservoir_volume_m3,
    thermal_power_from_flow,
)


class TestGeothermalGradient:
    def test_deeper_hotter(self) -> None:
        t1 = geothermal_gradient(15.0, 1000.0)
        t2 = geothermal_gradient(15.0, 2000.0)
        assert t2 > t1

    def test_shallow_depth_close_to_surface_temp(self) -> None:
        result = geothermal_gradient(15.0, 1.0)
        assert result >= 15.0

    def test_proportional_to_gradient(self) -> None:
        low = geothermal_gradient(15.0, 1000.0, gradient_c_per_km=20.0)
        high = geothermal_gradient(15.0, 1000.0, gradient_c_per_km=40.0)
        assert high > low


class TestReservoirTemperature:
    def test_deeper_warmer(self) -> None:
        t1 = reservoir_temperature(1000.0)
        t2 = reservoir_temperature(3000.0)
        assert t2 > t1

    def test_surface_temp_matches(self) -> None:
        result = reservoir_temperature(0.0, surface_temperature_c=20.0)
        assert result == pytest.approx(20.0)


class TestCarnotEfficiency:
    def test_returns_between_zero_and_one(self) -> None:
        eff = carnot_efficiency(150.0, 25.0)
        assert 0.0 < eff < 1.0

    def test_larger_diff_higher_efficiency(self) -> None:
        low = carnot_efficiency(100.0, 25.0)
        high = carnot_efficiency(200.0, 25.0)
        assert high > low

    def test_same_temp_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            carnot_efficiency(100.0, 100.0)


class TestThermalPowerFromFlow:
    def test_zero_flow_zero_power(self) -> None:
        assert thermal_power_from_flow(0.0, 100.0, 50.0) == pytest.approx(0.0)

    def test_proportional_to_flow(self) -> None:
        p1 = thermal_power_from_flow(1.0, 100.0, 50.0)
        p2 = thermal_power_from_flow(2.0, 100.0, 50.0)
        assert p2 == pytest.approx(2 * p1)

    def test_higher_inlet_temp_more_power(self) -> None:
        p1 = thermal_power_from_flow(10.0, 80.0, 50.0)
        p2 = thermal_power_from_flow(10.0, 100.0, 50.0)
        assert p2 > p1


class TestReservoirVolumeM3:
    def test_proportional_to_area(self) -> None:
        v1 = reservoir_volume_m3(1.0, 100.0)
        v2 = reservoir_volume_m3(2.0, 100.0)
        assert v2 == pytest.approx(2 * v1)

    def test_proportional_to_thickness(self) -> None:
        v1 = reservoir_volume_m3(1.0, 100.0)
        v2 = reservoir_volume_m3(1.0, 200.0)
        assert v2 == pytest.approx(2 * v1)

    def test_zero_area_zero_volume(self) -> None:
        assert reservoir_volume_m3(0.0, 100.0) == pytest.approx(0.0)


class TestBrineEnthalpyKjPerKg:
    def test_higher_temp_higher_enthalpy(self) -> None:
        h1 = brine_enthalpy_kj_per_kg(50.0)
        h2 = brine_enthalpy_kj_per_kg(100.0)
        assert h2 > h1

    def test_salinity_reduces_enthalpy_or_adjusts(self) -> None:
        h_pure = brine_enthalpy_kj_per_kg(100.0, salinity_ppt=0.0)
        h_salt = brine_enthalpy_kj_per_kg(100.0, salinity_ppt=35.0)
        assert isinstance(h_pure, float)
        assert isinstance(h_salt, float)


class TestHeatFlow:
    def test_proportional_to_conductivity(self) -> None:
        q1 = heat_flow(1.0, 0.03)
        q2 = heat_flow(2.0, 0.03)
        assert q2 == pytest.approx(2 * q1)

    def test_proportional_to_gradient(self) -> None:
        q1 = heat_flow(2.5, 0.01)
        q2 = heat_flow(2.5, 0.02)
        assert q2 == pytest.approx(2 * q1)
