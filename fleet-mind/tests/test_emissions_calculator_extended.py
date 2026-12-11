"""Extended tests for fleet-mind app/emissions_calculator.py."""

from __future__ import annotations

import pytest

from app.emissions_calculator import (
    ELECTRICITY_EMISSION_KG_PER_KWH,
    EMISSION_FACTORS_KG_PER_LITRE,
    FuelType,
    VehicleEmission,
    co2_kg,
    emissions_per_km,
    fleet_co2_kg,
)


def _make_emission(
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


class TestCo2Kg:
    def test_petrol_emission(self) -> None:
        e = _make_emission(FuelType.PETROL, fuel_litres=10.0)
        result = co2_kg(e)
        assert result == pytest.approx(10.0 * EMISSION_FACTORS_KG_PER_LITRE[FuelType.PETROL])

    def test_electric_zero_combustion(self) -> None:
        e = _make_emission(FuelType.ELECTRIC, fuel_litres=0.0, electricity_kwh=0.0)
        assert co2_kg(e) == pytest.approx(0.0)

    def test_electric_grid_emission(self) -> None:
        e = _make_emission(FuelType.ELECTRIC, fuel_litres=0.0, electricity_kwh=10.0)
        result = co2_kg(e)
        assert result == pytest.approx(10.0 * ELECTRICITY_EMISSION_KG_PER_KWH)

    def test_diesel_higher_than_petrol(self) -> None:
        petrol = co2_kg(_make_emission(FuelType.PETROL, fuel_litres=10.0))
        diesel = co2_kg(_make_emission(FuelType.DIESEL, fuel_litres=10.0))
        assert diesel > petrol

    def test_zero_fuel_zero_co2(self) -> None:
        e = _make_emission(FuelType.PETROL, fuel_litres=0.0)
        assert co2_kg(e) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "fuel_type",
        [FuelType.PETROL, FuelType.DIESEL, FuelType.LPG, FuelType.CNG],
    )
    def test_all_combustion_types_positive(self, fuel_type: FuelType) -> None:
        e = _make_emission(fuel_type, fuel_litres=10.0)
        assert co2_kg(e) > 0.0


class TestFleetCo2Kg:
    def test_empty_fleet_zero(self) -> None:
        assert fleet_co2_kg([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        e = _make_emission(FuelType.PETROL, fuel_litres=10.0)
        expected = co2_kg(e)
        assert fleet_co2_kg([e]) == pytest.approx(expected)

    def test_multiple_vehicles_sum(self) -> None:
        e1 = _make_emission(FuelType.PETROL, fuel_litres=10.0)
        e2 = _make_emission(FuelType.DIESEL, fuel_litres=5.0)
        expected = co2_kg(e1) + co2_kg(e2)
        assert fleet_co2_kg([e1, e2]) == pytest.approx(expected)


class TestEmissionsPerKm:
    def test_zero_km_returns_zero(self) -> None:
        assert emissions_per_km(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_km_returns_zero(self) -> None:
        assert emissions_per_km(100.0, -50.0) == pytest.approx(0.0)

    def test_correct_gcokm(self) -> None:
        result = emissions_per_km(1.0, 1.0)
        assert result == pytest.approx(1000.0)

    def test_typical_case(self) -> None:
        result = emissions_per_km(23.1, 100.0)
        assert result == pytest.approx(231.0)

    @pytest.mark.parametrize(
        "co2,km,expected_g_per_km",
        [
            (1.0, 10.0, 100.0),
            (10.0, 100.0, 100.0),
            (5.0, 50.0, 100.0),
        ],
    )
    def test_parametrised(self, co2: float, km: float, expected_g_per_km: float) -> None:
        assert emissions_per_km(co2, km) == pytest.approx(expected_g_per_km)
