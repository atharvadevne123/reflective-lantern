"""Extended tests for tidal_power – energy_density, annual_energy, resource_score, capacity_factor."""

from __future__ import annotations

import pytest

from app.tidal_power import (
    annual_tidal_energy_kwh,
    tidal_capacity_factor,
    tidal_energy_density,
    tidal_resource_score,
)


class TestTidalEnergyDensity:
    def test_zero_speed(self) -> None:
        assert tidal_energy_density(0.0) == pytest.approx(0.0)

    def test_1_m_s(self) -> None:
        assert tidal_energy_density(1.0) == pytest.approx(0.5 * 1025.0 * 1.0)

    def test_2_m_s(self) -> None:
        assert tidal_energy_density(2.0) == pytest.approx(0.5 * 1025.0 * 4.0)

    @pytest.mark.parametrize("speed", [0.5, 1.5, 3.0])
    def test_various_speeds(self, speed: float) -> None:
        assert tidal_energy_density(speed) == pytest.approx(0.5 * 1025.0 * speed**2, rel=1e-6)

    def test_custom_density(self) -> None:
        assert tidal_energy_density(2.0, seawater_density=1030.0) == pytest.approx(0.5 * 1030.0 * 4.0)

    def test_negative_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            tidal_energy_density(-1.0)


class TestAnnualTidalEnergyKwh:
    def test_basic_calculation(self) -> None:
        assert annual_tidal_energy_kwh(100.0, capacity_factor=0.35) == pytest.approx(100.0 * 8760.0 * 0.35)

    @pytest.mark.parametrize("cf", [0.1, 0.35, 0.5, 1.0])
    def test_valid_capacity_factors(self, cf: float) -> None:
        assert annual_tidal_energy_kwh(1.0, capacity_factor=cf) == pytest.approx(8760.0 * cf)

    def test_zero_rated_power_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_tidal_energy_kwh(0.0)

    def test_negative_rated_power_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_tidal_energy_kwh(-10.0)

    def test_zero_capacity_factor_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_tidal_energy_kwh(100.0, capacity_factor=0.0)

    def test_capacity_factor_above_1_raises(self) -> None:
        with pytest.raises(ValueError):
            annual_tidal_energy_kwh(100.0, capacity_factor=1.1)


class TestTidalResourceScore:
    def test_at_rated_speed_is_100(self) -> None:
        score = tidal_resource_score(2.5, cut_in_speed_m_s=0.5, rated_speed_m_s=2.5)
        assert score == pytest.approx(100.0)

    def test_below_cut_in_is_zero(self) -> None:
        score = tidal_resource_score(0.3, cut_in_speed_m_s=0.5, rated_speed_m_s=2.5)
        assert score == pytest.approx(0.0)

    def test_above_rated_clamps_to_100(self) -> None:
        score = tidal_resource_score(5.0, cut_in_speed_m_s=0.5, rated_speed_m_s=2.5)
        assert score == pytest.approx(100.0)

    def test_midpoint(self) -> None:
        score = tidal_resource_score(1.5, cut_in_speed_m_s=0.5, rated_speed_m_s=2.5)
        assert score == pytest.approx(50.0)

    def test_negative_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            tidal_resource_score(-1.0)

    def test_rated_le_cut_in_raises(self) -> None:
        with pytest.raises(ValueError):
            tidal_resource_score(1.0, cut_in_speed_m_s=2.0, rated_speed_m_s=1.5)


class TestTidalCapacityFactor:
    def test_full_utilisation_returns_one(self) -> None:
        assert tidal_capacity_factor(8760.0, 1.0) == pytest.approx(1.0)

    def test_half_utilisation_returns_half(self) -> None:
        assert tidal_capacity_factor(4380.0, 1.0) == pytest.approx(0.5)

    def test_zero_actual_kwh_returns_zero(self) -> None:
        assert tidal_capacity_factor(0.0, 500.0) == pytest.approx(0.0)

    def test_zero_rated_kw_returns_zero(self) -> None:
        assert tidal_capacity_factor(100.0, 0.0) == pytest.approx(0.0)

    def test_above_max_clamped(self) -> None:
        assert tidal_capacity_factor(10_000.0, 1.0) == pytest.approx(1.0)

    def test_negative_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            tidal_capacity_factor(-100.0, 500.0)

    @pytest.mark.parametrize(
        "actual,rated,hours,expected",
        [
            (1_000_000.0, 200.0, 8760.0, 1_000_000.0 / (200.0 * 8760.0)),
            (500_000.0, 100.0, 8760.0, min(1.0, 500_000.0 / (100.0 * 8760.0))),
        ],
    )
    def test_parametrized(self, actual: float, rated: float, hours: float, expected: float) -> None:
        assert tidal_capacity_factor(actual, rated, hours) == pytest.approx(expected, rel=1e-4)
