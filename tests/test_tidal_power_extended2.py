"""Extended tests (batch 2) for app.tidal_power."""

from __future__ import annotations

import pytest

from app.tidal_power import (
    annual_tidal_energy_kwh,
    current_power_density,
    tidal_capacity_factor,
    tidal_energy_density,
)


class TestAnnualTidalEnergyKwh:
    def test_proportional_to_rated_power(self) -> None:
        e1 = annual_tidal_energy_kwh(100.0)
        e2 = annual_tidal_energy_kwh(200.0)
        assert e2 == pytest.approx(2 * e1)

    def test_higher_capacity_factor_more_energy(self) -> None:
        low = annual_tidal_energy_kwh(100.0, capacity_factor=0.2)
        high = annual_tidal_energy_kwh(100.0, capacity_factor=0.5)
        assert high > low

    def test_zero_rated_power_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_tidal_energy_kwh(0.0)

    @pytest.mark.parametrize("rated,cf,expected", [
        (100.0, 1.0, 876000.0),
        (1000.0, 0.5, 4380000.0),
    ])
    def test_parametrized(self, rated: float, cf: float, expected: float) -> None:
        assert annual_tidal_energy_kwh(rated, cf) == pytest.approx(expected, rel=0.01)


class TestCurrentPowerDensity:
    def test_zero_speed_zero_density(self) -> None:
        assert current_power_density(0.0) == pytest.approx(0.0)

    def test_increases_with_speed(self) -> None:
        p1 = current_power_density(1.0)
        p2 = current_power_density(2.0)
        assert p2 > p1

    def test_cubic_relationship(self) -> None:
        p1 = current_power_density(1.0)
        p2 = current_power_density(2.0)
        assert p2 == pytest.approx(8 * p1, rel=0.01)


class TestTidalCapacityFactor:
    def test_full_production_returns_one(self) -> None:
        hours = 8760.0
        result = tidal_capacity_factor(100.0 * hours, 100.0, hours)
        assert result == pytest.approx(1.0)

    def test_half_production_returns_half(self) -> None:
        hours = 8760.0
        result = tidal_capacity_factor(50.0 * hours, 100.0, hours)
        assert result == pytest.approx(0.5)

    def test_zero_actual_returns_zero(self) -> None:
        assert tidal_capacity_factor(0.0, 100.0) == pytest.approx(0.0)


class TestTidalEnergyDensity:
    def test_zero_speed_zero_density(self) -> None:
        assert tidal_energy_density(0.0) == pytest.approx(0.0)

    def test_proportional_to_density(self) -> None:
        d1 = tidal_energy_density(2.0, seawater_density=1000.0)
        d2 = tidal_energy_density(2.0, seawater_density=2000.0)
        assert d2 == pytest.approx(2 * d1)

    def test_positive_speed_positive_density(self) -> None:
        assert tidal_energy_density(1.5) > 0.0
