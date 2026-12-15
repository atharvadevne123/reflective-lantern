"""Extended emissions calculator tests for Eco-Track — edge cases and parametrised checks."""

from __future__ import annotations

import pytest

from app.emissions_calculator import (
    EF,
    EmissionBreakdown,
    calculate_annual_footprint,
)


def test_negative_waste_savings_clamped_to_zero():
    result = calculate_annual_footprint(recycling_rate=1.0, transport_km_weekly=0)
    assert result.total >= 0.0


def test_total_never_negative():
    result = calculate_annual_footprint(recycling_rate=1.0)
    assert result.total >= 0.0


def test_heating_gas_calculated():
    result = calculate_annual_footprint(natural_gas_m3_monthly=50.0)
    expected = 50.0 * 12 * EF["natural_gas_m3"]
    assert result.heating == pytest.approx(expected, abs=1.0)


def test_food_meat_and_dairy_calculated():
    result = calculate_annual_footprint(meat_meals_per_week=7.0, dairy_servings_per_day=2.0)
    expected_meat = 7.0 * 52 * EF["beef_meal"]
    expected_dairy = 2.0 * 365 * EF["dairy_serving"]
    assert result.food == pytest.approx(expected_meat + expected_dairy, abs=1.0)


def test_emission_breakdown_all_categories_non_negative():
    b = EmissionBreakdown(
        transport=100, flights=200, electricity=50, heating=80, food=300, waste_savings=30
    )
    assert b.transport >= 0
    assert b.flights >= 0
    assert b.electricity >= 0
    assert b.heating >= 0
    assert b.food >= 0


def test_as_dict_contains_all_expected_keys():
    b = EmissionBreakdown(
        transport=200, flights=100, electricity=150, heating=50, food=400, waste_savings=20
    )
    d = b.as_dict()
    expected_keys = {
        "transport_kg",
        "flights_kg",
        "electricity_kg",
        "heating_kg",
        "food_kg",
        "waste_savings_kg",
        "total_kg",
    }
    assert expected_keys.issubset(set(d.keys()))


def test_uk_grid_lower_than_us():
    uk = calculate_annual_footprint(electricity_kwh_monthly=300.0, grid_region="uk")
    us = calculate_annual_footprint(electricity_kwh_monthly=300.0, grid_region="us")
    assert uk.electricity < us.electricity


def test_train_lower_emissions_than_car():
    car = calculate_annual_footprint(transport_km_weekly=200.0, transport_mode="car_petrol")
    train = calculate_annual_footprint(transport_km_weekly=200.0, transport_mode="train")
    assert train.transport < car.transport


@pytest.mark.parametrize(
    "grid_region,expected_ef_key",
    [
        ("uk", "electricity_kwh_uk"),
        ("us", "electricity_kwh_us"),
        ("global", "electricity_kwh_global"),
    ],
)
def test_grid_region_uses_correct_emission_factor(grid_region: str, expected_ef_key: str):
    result = calculate_annual_footprint(electricity_kwh_monthly=100.0, grid_region=grid_region)
    expected = 100.0 * 12 * EF[expected_ef_key]
    assert result.electricity == pytest.approx(expected, abs=1.0)


def test_zero_recycling_adds_full_waste_baseline():
    no_recycle = calculate_annual_footprint(recycling_rate=0.0)
    full_recycle = calculate_annual_footprint(recycling_rate=1.0)
    assert full_recycle.waste_savings == pytest.approx(200.0, abs=0.1)
    assert no_recycle.waste_savings == pytest.approx(0.0, abs=0.1)


def test_emission_breakdown_total_property_sums_categories():
    b = EmissionBreakdown(
        transport=500, flights=300, electricity=200, heating=100, food=400, waste_savings=50
    )
    expected = 500 + 300 + 200 + 100 + 400 - 50
    assert b.total == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize(
    "flight_type,ef_key",
    [
        ("short", "flight_short_hour"),
        ("long", "flight_long_hour"),
    ],
)
def test_flight_type_selects_correct_factor(flight_type: str, ef_key: str):
    result = calculate_annual_footprint(flight_hours_annual=5.0, flight_type=flight_type)
    expected = 5.0 * EF[ef_key]
    assert result.flights == pytest.approx(expected, abs=0.5)
