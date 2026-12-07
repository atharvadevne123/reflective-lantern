"""Extended tests for fleet-mind app/emissions_calculator.py."""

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


class TestCo2KgExtended:
    def test_lpg_emission(self) -> None:
        e = VehicleEmission("v1", FuelType.LPG, fuel_consumed_litres=10.0)
        assert co2_kg(e) == pytest.approx(15.1, abs=0.01)

    def test_cng_emission(self) -> None:
        e = VehicleEmission("v1", FuelType.CNG, fuel_consumed_litres=10.0)
        assert co2_kg(e) == pytest.approx(20.4, abs=0.01)

    def test_electric_custom_grid_intensity(self) -> None:
        e = VehicleEmission("v1", FuelType.ELECTRIC, electricity_consumed_kwh=100.0)
        result = co2_kg(e, grid_intensity=0.5)
        assert result == pytest.approx(50.0, abs=0.01)

    def test_zero_fuel_zero_co2(self) -> None:
        e = VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=0.0)
        assert co2_kg(e) == pytest.approx(0.0)

    def test_combined_electric_and_combustion_additive(self) -> None:
        e = VehicleEmission(
            "v1",
            FuelType.PETROL,
            fuel_consumed_litres=10.0,
            electricity_consumed_kwh=100.0,
        )
        petrol_only = VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=10.0)
        assert co2_kg(e) > co2_kg(petrol_only)

    def test_default_grid_intensity_matches_constant(self) -> None:
        e = VehicleEmission("v1", FuelType.ELECTRIC, electricity_consumed_kwh=1.0)
        assert co2_kg(e) == pytest.approx(ELECTRICITY_EMISSION_KG_PER_KWH, abs=0.001)

    @pytest.mark.parametrize("fuel_type", list(FuelType))
    def test_non_negative_co2_for_all_fuel_types(self, fuel_type: FuelType) -> None:
        e = VehicleEmission(
            "v1", fuel_type, fuel_consumed_litres=10.0, electricity_consumed_kwh=5.0
        )
        assert co2_kg(e) >= 0.0


class TestFleetCo2KgExtended:
    def test_mixed_fleet(self) -> None:
        emissions = [
            VehicleEmission("v1", FuelType.PETROL, fuel_consumed_litres=10.0),
            VehicleEmission("v2", FuelType.DIESEL, fuel_consumed_litres=10.0),
            VehicleEmission("v3", FuelType.ELECTRIC, electricity_consumed_kwh=0.0),
        ]
        total = fleet_co2_kg(emissions)
        assert total == pytest.approx(23.1 + 26.8, abs=0.1)

    def test_single_vehicle_matches_co2_kg(self) -> None:
        e = VehicleEmission("v1", FuelType.DIESEL, fuel_consumed_litres=20.0)
        assert fleet_co2_kg([e]) == pytest.approx(co2_kg(e), rel=1e-6)

    def test_fleet_always_non_negative(self) -> None:
        emissions = [VehicleEmission("v1", FuelType.ELECTRIC, fuel_consumed_litres=0.0)]
        assert fleet_co2_kg(emissions) >= 0.0


class TestEmissionsPerKmExtended:
    def test_negative_km_returns_zero(self) -> None:
        assert emissions_per_km(100.0, -10.0) == pytest.approx(0.0)

    def test_proportional_to_co2(self) -> None:
        assert emissions_per_km(20.0, 100.0) == pytest.approx(
            2 * emissions_per_km(10.0, 100.0), rel=1e-6
        )

    def test_inversely_proportional_to_km(self) -> None:
        assert emissions_per_km(10.0, 200.0) == pytest.approx(
            0.5 * emissions_per_km(10.0, 100.0), rel=1e-6
        )

    @pytest.mark.parametrize(
        ("co2", "km", "expected"),
        [
            (5.0, 100.0, 50.0),
            (20.0, 200.0, 100.0),
            (30.0, 300.0, 100.0),
        ],
    )
    def test_known_values(self, co2: float, km: float, expected: float) -> None:
        assert emissions_per_km(co2, km) == pytest.approx(expected, abs=0.01)


class TestCarbonIntensityTierExtended:
    @pytest.mark.parametrize(
        ("gco2", "expected_tier"),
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
            (500.0, "E"),
        ],
    )
    def test_tier_boundaries(self, gco2: float, expected_tier: str) -> None:
        assert carbon_intensity_tier(gco2) == expected_tier

    def test_tier_always_a_through_e(self) -> None:
        for gco2 in [0, 50, 100, 150, 200, 1000]:
            assert carbon_intensity_tier(float(gco2)) in {"A", "B", "C", "D", "E"}

    def test_emission_factors_all_non_negative(self) -> None:
        for fuel, factor in EMISSION_FACTORS_KG_PER_LITRE.items():
            assert factor >= 0.0, f"{fuel} has negative emission factor"
