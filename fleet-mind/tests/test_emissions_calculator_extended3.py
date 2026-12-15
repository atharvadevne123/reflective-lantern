"""Further extended emissions calculator tests for Fleet-Mind."""

from __future__ import annotations

import pytest

from app.emissions_calculator import (
    ELECTRICITY_EMISSION_KG_PER_KWH,
    EMISSION_FACTORS_KG_PER_LITRE,
    FuelType,
    VehicleEmission,
    co2_kg,
)


def test_co2_kg_petrol_basic():
    emission = VehicleEmission(
        vehicle_id="V001", fuel_type=FuelType.PETROL, fuel_consumed_litres=10.0
    )
    result = co2_kg(emission)
    assert result == pytest.approx(23.1, abs=0.1)


def test_co2_kg_diesel_higher_than_petrol():
    petrol = VehicleEmission(
        vehicle_id="V001", fuel_type=FuelType.PETROL, fuel_consumed_litres=10.0
    )
    diesel = VehicleEmission(
        vehicle_id="V002", fuel_type=FuelType.DIESEL, fuel_consumed_litres=10.0
    )
    assert co2_kg(diesel) > co2_kg(petrol)


def test_co2_kg_electric_zero_fuel():
    emission = VehicleEmission(
        vehicle_id="V003",
        fuel_type=FuelType.ELECTRIC,
        fuel_consumed_litres=0.0,
        electricity_consumed_kwh=0.0,
    )
    result = co2_kg(emission)
    assert result == 0.0


def test_co2_kg_electric_with_electricity():
    emission = VehicleEmission(
        vehicle_id="V004",
        fuel_type=FuelType.ELECTRIC,
        fuel_consumed_litres=0.0,
        electricity_consumed_kwh=100.0,
    )
    result = co2_kg(emission)
    assert result == pytest.approx(100.0 * ELECTRICITY_EMISSION_KG_PER_KWH)


def test_co2_kg_zero_consumption():
    emission = VehicleEmission(
        vehicle_id="V005", fuel_type=FuelType.PETROL, fuel_consumed_litres=0.0
    )
    result = co2_kg(emission)
    assert result == 0.0


def test_co2_kg_non_negative():
    emission = VehicleEmission(
        vehicle_id="V006", fuel_type=FuelType.DIESEL, fuel_consumed_litres=50.0
    )
    result = co2_kg(emission)
    assert result >= 0.0


def test_emission_factors_all_non_negative():
    for fuel_type, factor in EMISSION_FACTORS_KG_PER_LITRE.items():
        assert factor >= 0.0, f"Negative factor for {fuel_type}"


def test_emission_factors_electric_is_zero():
    assert EMISSION_FACTORS_KG_PER_LITRE[FuelType.ELECTRIC] == 0.0


def test_electricity_emission_factor_positive():
    assert ELECTRICITY_EMISSION_KG_PER_KWH > 0.0


def test_fuel_type_enum_values():
    assert str(FuelType.PETROL) == "petrol"
    assert str(FuelType.DIESEL) == "diesel"
    assert str(FuelType.ELECTRIC) == "electric"


@pytest.mark.parametrize(
    "fuel_type",
    [FuelType.PETROL, FuelType.DIESEL, FuelType.LPG, FuelType.CNG],
)
def test_combustion_fuels_have_nonzero_factor(fuel_type):
    assert EMISSION_FACTORS_KG_PER_LITRE[fuel_type] > 0.0


@pytest.mark.parametrize(
    "fuel_type,litres",
    [
        (FuelType.PETROL, 10.0),
        (FuelType.DIESEL, 10.0),
        (FuelType.LPG, 10.0),
    ],
)
def test_co2_kg_scales_with_litres(fuel_type, litres):
    e1 = VehicleEmission(vehicle_id="V1", fuel_type=fuel_type, fuel_consumed_litres=litres)
    e2 = VehicleEmission(vehicle_id="V2", fuel_type=fuel_type, fuel_consumed_litres=litres * 2)
    assert co2_kg(e2) == pytest.approx(co2_kg(e1) * 2)
