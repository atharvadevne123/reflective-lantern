"""Emissions calculator tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.emissions_calculator import (
    EF,
    EmissionBreakdown,
    calculate_annual_footprint,
)


def test_zero_inputs_zero_total():
    result = calculate_annual_footprint()
    assert result.total == 0.0


def test_transport_co2_calculated():
    result = calculate_annual_footprint(transport_km_weekly=100.0, transport_mode="car_petrol")
    expected = 100.0 * 52 * EF["car_petrol_km"]
    assert result.transport == pytest.approx(expected, abs=1.0)


def test_ev_lower_than_petrol():
    petrol = calculate_annual_footprint(transport_km_weekly=100.0, transport_mode="car_petrol")
    ev = calculate_annual_footprint(transport_km_weekly=100.0, transport_mode="car_ev")
    assert ev.transport < petrol.transport


def test_flight_co2_calculated():
    result = calculate_annual_footprint(flight_hours_annual=10.0, flight_type="short")
    expected = 10.0 * EF["flight_short_hour"]
    assert result.flights == pytest.approx(expected, abs=1.0)


def test_long_haul_lower_per_hour_than_short():
    short = calculate_annual_footprint(flight_hours_annual=10.0, flight_type="short")
    long = calculate_annual_footprint(flight_hours_annual=10.0, flight_type="long")
    assert long.flights < short.flights


def test_electricity_co2_calculated():
    result = calculate_annual_footprint(electricity_kwh_monthly=300.0, grid_region="global")
    expected = 300.0 * 12 * EF["electricity_kwh_global"]
    assert result.electricity == pytest.approx(expected, abs=1.0)


def test_recycling_reduces_total():
    low_recycling = calculate_annual_footprint(recycling_rate=0.0)
    high_recycling = calculate_annual_footprint(recycling_rate=1.0)
    assert high_recycling.total < low_recycling.total


def test_emission_breakdown_total():
    b = EmissionBreakdown(
        transport=1000, flights=500, electricity=800, heating=600, food=1200, waste_savings=100
    )
    assert b.total == pytest.approx(4000.0, abs=1.0)


def test_emission_breakdown_as_dict_keys():
    b = EmissionBreakdown(transport=1000)
    d = b.as_dict()
    for key in ["transport_kg", "flights_kg", "electricity_kg", "food_kg", "total_kg"]:
        assert key in d


@pytest.mark.parametrize("transport_mode", ["car_petrol", "car_diesel", "car_ev", "bus", "train"])
def test_known_transport_modes(transport_mode):
    result = calculate_annual_footprint(transport_km_weekly=50.0, transport_mode=transport_mode)
    assert result.transport >= 0
