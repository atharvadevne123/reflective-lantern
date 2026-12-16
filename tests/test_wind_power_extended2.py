"""Extended tests (batch 2) for app.wind_power."""
import math

import pytest

from app.wind_power import (
    annual_energy_output_kwh,
    rotor_swept_area,
    turbine_power_kw,
    wind_power_density,
    wind_speed_at_height,
)


class TestTurbinePowerKw:
    def test_zero_speed_zero_power(self) -> None:
        assert turbine_power_kw(0.0, 50.0) == pytest.approx(0.0)

    def test_proportional_to_cube_of_speed(self) -> None:
        p1 = turbine_power_kw(5.0, 50.0)
        p2 = turbine_power_kw(10.0, 50.0)
        assert p2 == pytest.approx(8 * p1, rel=1e-3)

    def test_larger_rotor_more_power(self) -> None:
        p1 = turbine_power_kw(10.0, 50.0)
        p2 = turbine_power_kw(10.0, 100.0)
        assert p2 > p1

    def test_non_negative(self) -> None:
        result = turbine_power_kw(8.0, 80.0)
        assert result >= 0.0


class TestWindPowerDensity:
    def test_zero_speed_zero_density(self) -> None:
        assert wind_power_density(0.0) == pytest.approx(0.0)

    def test_proportional_to_cube_of_speed(self) -> None:
        d1 = wind_power_density(5.0)
        d2 = wind_power_density(10.0)
        assert d2 == pytest.approx(8 * d1, rel=1e-3)

    def test_known_value(self) -> None:
        # 0.5 * 1.225 * 10^3 = 612.5 W/m2
        assert wind_power_density(10.0) == pytest.approx(612.5)


class TestRotorSweptArea:
    def test_known_value(self) -> None:
        # pi * (25)^2 = pi * 625 ≈ 1963.5
        assert rotor_swept_area(50.0) == pytest.approx(math.pi * 625, rel=1e-4)

    def test_proportional_to_diameter_squared(self) -> None:
        a1 = rotor_swept_area(50.0)
        a2 = rotor_swept_area(100.0)
        assert a2 == pytest.approx(4 * a1, rel=1e-4)

    def test_zero_diameter_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            rotor_swept_area(0.0)


class TestWindSpeedAtHeight:
    def test_same_height_same_speed(self) -> None:
        result = wind_speed_at_height(10.0, 50.0, 50.0)
        assert result == pytest.approx(10.0)

    def test_higher_height_higher_speed(self) -> None:
        result = wind_speed_at_height(8.0, 10.0, 80.0)
        assert result > 8.0

    def test_power_law_proportionality(self) -> None:
        s1 = wind_speed_at_height(8.0, 10.0, 80.0)
        s2 = wind_speed_at_height(8.0, 10.0, 160.0)
        assert s2 > s1


class TestAnnualEnergyOutputKwh:
    def test_known_value(self) -> None:
        # 1000 kW * 0.3 * 8760 h = 2,628,000 kWh
        assert annual_energy_output_kwh(1000.0, 0.3) == pytest.approx(2628000.0)

    def test_zero_capacity_factor_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_energy_output_kwh(1000.0, 0.0)

    def test_proportional_to_rated_kw(self) -> None:
        e1 = annual_energy_output_kwh(1000.0, 0.35)
        e2 = annual_energy_output_kwh(2000.0, 0.35)
        assert e2 == pytest.approx(2 * e1)
