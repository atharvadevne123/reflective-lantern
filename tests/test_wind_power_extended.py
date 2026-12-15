"""Extended tests for wind_power functions: turbine_noise_db, rotor_swept_area, etc."""

from __future__ import annotations

import math

import pytest

from app.wind_power import (
    annual_energy_output_kwh,
    rotor_swept_area,
    turbine_noise_db,
    turbine_power_kw,
    wind_power_density,
)


class TestTurbineNoiseDb:
    def test_at_reference_speed_returns_reference_noise(self) -> None:
        assert turbine_noise_db(8.0, 100.0, 8.0) == pytest.approx(100.0, rel=1e-4)

    def test_zero_wind_speed_returns_zero(self) -> None:
        assert turbine_noise_db(0.0) == 0.0

    def test_higher_speed_gives_more_noise(self) -> None:
        low = turbine_noise_db(5.0)
        high = turbine_noise_db(10.0)
        assert high > low

    def test_negative_wind_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(-1.0)

    def test_zero_reference_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(8.0, reference_speed_m_per_s=0.0)

    def test_negative_reference_noise_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_noise_db(8.0, reference_noise_db=-5.0)

    @pytest.mark.parametrize(
        "speed,ref_noise,ref_speed,exp,approx_expected",
        [
            (8.0, 100.0, 8.0, 1.5, 100.0),
            (4.0, 100.0, 8.0, 1.5, 100.0 * (0.5**1.5)),
            (16.0, 100.0, 8.0, 1.5, 100.0 * (2.0**1.5)),
        ],
    )
    def test_parametrized(
        self,
        speed: float,
        ref_noise: float,
        ref_speed: float,
        exp: float,
        approx_expected: float,
    ) -> None:
        result = turbine_noise_db(speed, ref_noise, ref_speed, exp)
        assert result == pytest.approx(approx_expected, rel=1e-4)


class TestRotorSweptArea:
    def test_known_diameter(self) -> None:
        area = rotor_swept_area(2.0)
        assert area == pytest.approx(math.pi, rel=1e-4)

    def test_zero_diameter_raises(self) -> None:
        with pytest.raises(ValueError):
            rotor_swept_area(0.0)

    def test_negative_diameter_raises(self) -> None:
        with pytest.raises(ValueError):
            rotor_swept_area(-1.0)

    @pytest.mark.parametrize(
        "diameter,expected_area",
        [
            (1.0, math.pi * 0.25),
            (10.0, math.pi * 25.0),
        ],
    )
    def test_parametrized(self, diameter: float, expected_area: float) -> None:
        assert rotor_swept_area(diameter) == pytest.approx(expected_area, rel=1e-4)


class TestWindPowerDensity:
    def test_zero_wind_zero_density(self) -> None:
        assert wind_power_density(0.0) == pytest.approx(0.0)

    def test_negative_wind_raises(self) -> None:
        with pytest.raises(ValueError):
            wind_power_density(-1.0)

    def test_doubles_with_cube_law(self) -> None:
        d1 = wind_power_density(10.0)
        d2 = wind_power_density(20.0)
        assert d2 == pytest.approx(d1 * 8, rel=1e-3)


class TestTurbinePowerKw:
    def test_zero_wind_zero_power(self) -> None:
        assert turbine_power_kw(0.0, 50.0) == pytest.approx(0.0)

    def test_positive_power_for_positive_wind(self) -> None:
        assert turbine_power_kw(10.0, 50.0) > 0

    def test_negative_wind_raises(self) -> None:
        with pytest.raises(ValueError):
            turbine_power_kw(-1.0, 50.0)


class TestAnnualEnergyOutput:
    def test_full_capacity_factor(self) -> None:
        assert annual_energy_output_kwh(1.0, 1.0) == pytest.approx(8760.0)

    def test_typical_capacity_factor(self) -> None:
        result = annual_energy_output_kwh(1.0, 0.35)
        assert result == pytest.approx(3066.0)

    def test_zero_rated_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_energy_output_kwh(0.0, 0.35)
