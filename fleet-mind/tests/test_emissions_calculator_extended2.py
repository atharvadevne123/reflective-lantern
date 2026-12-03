"""Extended tests for fleet-mind app/emissions_calculator.py (batch 2)."""

from __future__ import annotations

import pytest

from app.emissions_calculator import (
    ELECTRICITY_EMISSION_KG_PER_KWH,
    EMISSION_FACTORS_KG_PER_LITRE,
    FuelType,
    VehicleEmission,
    carbon_intensity_tier,
    co2_kg,
    emissions_per_km,
    fleet_co2_kg,
)


def _emission(
    fuel_type: FuelType = FuelType.PETROL,
    fuel_litres: float = 10.0,
    electricity_kwh: float = 0.0,
) -> VehicleEmission:
    return VehicleEmission(
        vehicle_id="V1",
        fuel_type=fuel_type,
        fuel_consumed_litres=fuel_litres,
        electricity_consumed_kwh=electricity_kwh,
    )


class TestCo2KgExtended:
    def test_petrol_co2(self) -> None:
        e = _emission(FuelType.PETROL, 10.0)
        assert co2_kg(e) == pytest.approx(23.1)

    def test_diesel_co2(self) -> None:
        e = _emission(FuelType.DIESEL, 10.0)
        assert co2_kg(e) == pytest.approx(26.8)

    def test_lpg_co2(self) -> None:
        e = _emission(FuelType.LPG, 10.0)
        assert co2_kg(e) == pytest.approx(15.1)

    def test_electric_combustion_zero(self) -> None:
        e = _emission(FuelType.ELECTRIC, 0.0, electricity_kwh=100.0)
        assert e.fuel_consumed_litres == 0.0

    def test_electric_co2_from_grid(self) -> None:
        e = _emission(FuelType.ELECTRIC, 0.0, electricity_kwh=100.0)
        expected = 100.0 * ELECTRICITY_EMISSION_KG_PER_KWH
        assert co2_kg(e) == pytest.approx(expected)

    def test_zero_fuel_zero_combustion(self) -> None:
        e = _emission(FuelType.PETROL, 0.0)
        assert co2_kg(e) == pytest.approx(0.0)

    def test_custom_grid_intensity(self) -> None:
        e = _emission(FuelType.ELECTRIC, 0.0, electricity_kwh=10.0)
        assert co2_kg(e, grid_intensity=0.5) == pytest.approx(5.0)


class TestFleetCo2KgExtended:
    def test_empty_returns_zero(self) -> None:
        assert fleet_co2_kg([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        e = _emission(FuelType.PETROL, 10.0)
        assert fleet_co2_kg([e]) == pytest.approx(co2_kg(e))

    def test_sum_of_multiple(self) -> None:
        e1 = _emission(FuelType.PETROL, 10.0)
        e2 = _emission(FuelType.DIESEL, 10.0)
        expected = co2_kg(e1) + co2_kg(e2)
        assert fleet_co2_kg([e1, e2]) == pytest.approx(expected)


class TestEmissionsPerKmExtended:
    def test_zero_km_returns_zero(self) -> None:
        assert emissions_per_km(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_km_returns_zero(self) -> None:
        assert emissions_per_km(100.0, -50.0) == pytest.approx(0.0)

    def test_simple_calculation(self) -> None:
        assert emissions_per_km(1.0, 10.0) == pytest.approx(100.0)

    def test_zero_co2_returns_zero(self) -> None:
        assert emissions_per_km(0.0, 100.0) == pytest.approx(0.0)


class TestCarbonIntensityTierExtended:
    def test_very_low_is_A(self) -> None:
        assert carbon_intensity_tier(0.0) == "A"

    def test_below_50_is_A(self) -> None:
        assert carbon_intensity_tier(49.9) == "A"

    def test_50_is_B(self) -> None:
        assert carbon_intensity_tier(50.0) == "B"

    def test_below_100_is_B(self) -> None:
        assert carbon_intensity_tier(99.9) == "B"

    def test_100_is_C(self) -> None:
        assert carbon_intensity_tier(100.0) == "C"

    def test_150_is_D(self) -> None:
        assert carbon_intensity_tier(150.0) == "D"

    def test_200_is_E(self) -> None:
        assert carbon_intensity_tier(200.0) == "E"

    def test_high_emissions_is_E(self) -> None:
        assert carbon_intensity_tier(999.0) == "E"

    @pytest.mark.parametrize("gco2,expected_tier", [
        (0.0, "A"), (25.0, "A"), (50.0, "B"), (75.0, "B"),
        (100.0, "C"), (125.0, "C"), (150.0, "D"), (175.0, "D"),
        (200.0, "E"), (500.0, "E"),
    ])
    def test_tier_mapping(self, gco2: float, expected_tier: str) -> None:
        assert carbon_intensity_tier(gco2) == expected_tier


class TestEmissionFactorsExtended:
    def test_all_fuel_types_have_factors(self) -> None:
        for ft in FuelType:
            assert ft in EMISSION_FACTORS_KG_PER_LITRE

    def test_electric_factor_is_zero(self) -> None:
        assert EMISSION_FACTORS_KG_PER_LITRE[FuelType.ELECTRIC] == pytest.approx(0.0)

    def test_diesel_higher_than_petrol(self) -> None:
        assert EMISSION_FACTORS_KG_PER_LITRE[FuelType.DIESEL] > EMISSION_FACTORS_KG_PER_LITRE[FuelType.PETROL]
