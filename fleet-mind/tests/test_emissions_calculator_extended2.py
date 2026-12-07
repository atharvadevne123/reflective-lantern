"""Second extended tests for fleet-mind emissions calculator."""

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


class TestCo2Kg:
    def test_petrol_emission(self):
        e = VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=10.0)
        result = co2_kg(e)
        assert result == pytest.approx(23.1)

    def test_diesel_emission(self):
        e = VehicleEmission("v1", FuelType.DIESEL, fuel_consumed_litres=10.0)
        result = co2_kg(e)
        assert result == pytest.approx(26.8)

    def test_electric_zero_combustion(self):
        e = VehicleEmission("v1", FuelType.ELECTRIC, electricity_consumed_kwh=100.0)
        result = co2_kg(e)
        assert result == pytest.approx(100.0 * ELECTRICITY_EMISSION_KG_PER_KWH)

    def test_electric_zero_fuel(self):
        e = VehicleEmission("v1", FuelType.ELECTRIC, fuel_consumed_litres=10.0)
        result = co2_kg(e)
        assert result == pytest.approx(0.0)

    def test_zero_consumption(self):
        e = VehicleEmission("v1", FuelType.PETROL)
        assert co2_kg(e) == pytest.approx(0.0)

    def test_custom_grid_intensity(self):
        e = VehicleEmission("v1", FuelType.ELECTRIC, electricity_consumed_kwh=10.0)
        result = co2_kg(e, grid_intensity=0.5)
        assert result == pytest.approx(5.0)

    @pytest.mark.parametrize(
        "fuel_type", [FuelType.PETROL, FuelType.DIESEL, FuelType.LPG, FuelType.CNG]
    )
    def test_all_combustion_fuels_positive(self, fuel_type):
        e = VehicleEmission("v1", fuel_type, fuel_consumed_litres=10.0)
        assert co2_kg(e) > 0.0


class TestFleetCo2Kg:
    def test_empty_fleet(self):
        assert fleet_co2_kg([]) == 0.0

    def test_single_vehicle(self):
        e = VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=10.0)
        assert fleet_co2_kg([e]) == pytest.approx(co2_kg(e))

    def test_sum_multiple_vehicles(self):
        emissions = [
            VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=10.0),
            VehicleEmission("v2", FuelType.DIESEL, fuel_consumed_litres=10.0),
        ]
        result = fleet_co2_kg(emissions)
        assert result == pytest.approx(23.1 + 26.8)


class TestEmissionsPerKm:
    def test_basic(self):
        result = emissions_per_km(23.1, 100.0)
        assert result == pytest.approx(231.0)

    def test_zero_distance_returns_zero(self):
        assert emissions_per_km(10.0, 0.0) == 0.0

    def test_negative_distance_returns_zero(self):
        assert emissions_per_km(10.0, -50.0) == 0.0

    def test_proportional(self):
        r1 = emissions_per_km(10.0, 100.0)
        r2 = emissions_per_km(20.0, 100.0)
        assert r2 == pytest.approx(2 * r1)


class TestCarbonIntensityTier:
    def test_tier_a_below_50(self):
        assert carbon_intensity_tier(49.9) == "A"

    def test_tier_b(self):
        assert carbon_intensity_tier(75.0) == "B"

    def test_tier_c(self):
        assert carbon_intensity_tier(120.0) == "C"

    def test_tier_d(self):
        assert carbon_intensity_tier(175.0) == "D"

    def test_tier_e_at_200(self):
        assert carbon_intensity_tier(200.0) == "E"

    def test_tier_e_above_200(self):
        assert carbon_intensity_tier(999.0) == "E"

    def test_exact_boundary_50_is_b(self):
        assert carbon_intensity_tier(50.0) == "B"

    @pytest.mark.parametrize(
        "gco2,expected_tier",
        [
            (0.0, "A"),
            (49.9, "A"),
            (50.0, "B"),
            (99.9, "B"),
            (100.0, "C"),
            (149.9, "C"),
            (150.0, "D"),
            (199.9, "D"),
            (200.0, "E"),
        ],
    )
    def test_tier_boundaries(self, gco2, expected_tier):
        assert carbon_intensity_tier(gco2) == expected_tier


class TestEmissionFactors:
    def test_all_fuel_types_have_factors(self):
        for fuel in [
            FuelType.PETROL,
            FuelType.DIESEL,
            FuelType.LPG,
            FuelType.CNG,
            FuelType.ELECTRIC,
        ]:
            assert fuel in EMISSION_FACTORS_KG_PER_LITRE

    def test_electric_factor_zero(self):
        assert EMISSION_FACTORS_KG_PER_LITRE[FuelType.ELECTRIC] == 0.0

    def test_diesel_higher_than_petrol(self):
        assert (
            EMISSION_FACTORS_KG_PER_LITRE[FuelType.DIESEL]
            > EMISSION_FACTORS_KG_PER_LITRE[FuelType.PETROL]
        )
