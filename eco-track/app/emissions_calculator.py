"""Standalone emissions calculator with unit conversions and category breakdowns."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Emission factors in kg CO2e per unit
EF = {
    # Transport (per km)
    "car_petrol_km": 0.21,
    "car_diesel_km": 0.17,
    "car_ev_km": 0.07,
    "bus_km": 0.089,
    "train_km": 0.041,
    "motorbike_km": 0.11,
    # Flights (per hour)
    "flight_short_hour": 255.0,
    "flight_long_hour": 195.0,
    # Energy (per unit)
    "electricity_kwh_uk": 0.207,
    "electricity_kwh_us": 0.386,
    "electricity_kwh_global": 0.233,
    "natural_gas_m3": 1.9,
    "natural_gas_kwh": 0.203,
    "heating_oil_litre": 2.68,
    # Food (per meal / serving / kg)
    "beef_meal": 6.6,
    "lamb_meal": 5.8,
    "pork_meal": 2.9,
    "chicken_meal": 1.5,
    "fish_meal": 1.3,
    "vegetarian_meal": 0.8,
    "vegan_meal": 0.5,
    "dairy_serving": 0.72,
    "cheese_kg": 10.5,
}


@dataclass
class EmissionBreakdown:
    """Detailed emission breakdown by category in kg CO2e per year."""

    transport: float = 0.0
    flights: float = 0.0
    electricity: float = 0.0
    heating: float = 0.0
    food: float = 0.0
    waste_savings: float = 0.0

    @property
    def total(self) -> float:
        """Return total annual CO2 footprint in kg."""
        return max(
            0.0,
            self.transport
            + self.flights
            + self.electricity
            + self.heating
            + self.food
            - self.waste_savings,
        )

    def as_dict(self) -> dict[str, Any]:
        """Return breakdown as a serialisable dict with totals."""
        return {
            "transport_kg": round(self.transport, 1),
            "flights_kg": round(self.flights, 1),
            "electricity_kg": round(self.electricity, 1),
            "heating_kg": round(self.heating, 1),
            "food_kg": round(self.food, 1),
            "waste_savings_kg": round(self.waste_savings, 1),
            "total_kg": round(self.total, 1),
        }


def calculate_annual_footprint(
    transport_km_weekly: float = 0.0,
    transport_mode: str = "car_petrol",
    flight_hours_annual: float = 0.0,
    flight_type: str = "short",
    electricity_kwh_monthly: float = 0.0,
    grid_region: str = "global",
    natural_gas_m3_monthly: float = 0.0,
    meat_meals_per_week: float = 0.0,
    dairy_servings_per_day: float = 0.0,
    recycling_rate: float = 0.5,
) -> EmissionBreakdown:
    """Calculate a full annual CO2 breakdown from activity inputs.

    Args:
        transport_km_weekly: Weekly distance by primary mode in km.
        transport_mode: One of 'car_petrol', 'car_diesel', 'car_ev', 'bus', 'train'.
        flight_hours_annual: Total flight hours per year.
        flight_type: 'short' or 'long'.
        electricity_kwh_monthly: Monthly electricity consumption in kWh.
        grid_region: Electricity grid region: 'uk', 'us', or 'global'.
        natural_gas_m3_monthly: Monthly natural gas in cubic metres.
        meat_meals_per_week: Meat-containing meals per week.
        dairy_servings_per_day: Dairy servings per day.
        recycling_rate: Fraction of waste recycled (0–1).

    Returns:
        EmissionBreakdown with per-category and total annual CO2 in kg.
    """
    transport_ef_key = f"{transport_mode}_km"
    transport_ef = EF.get(transport_ef_key, EF["car_petrol_km"])
    transport_annual = transport_km_weekly * 52 * transport_ef

    flight_ef = EF["flight_long_hour"] if flight_type == "long" else EF["flight_short_hour"]
    flight_annual = flight_hours_annual * flight_ef

    elec_ef_key = f"electricity_kwh_{grid_region}"
    elec_ef = EF.get(elec_ef_key, EF["electricity_kwh_global"])
    electricity_annual = electricity_kwh_monthly * 12 * elec_ef

    heating_annual = natural_gas_m3_monthly * 12 * EF["natural_gas_m3"]

    food_annual = (
        meat_meals_per_week * 52 * EF["beef_meal"]
        + dairy_servings_per_day * 365 * EF["dairy_serving"]
    )

    waste_savings = recycling_rate * 200.0

    return EmissionBreakdown(
        transport=round(transport_annual, 1),
        flights=round(flight_annual, 1),
        electricity=round(electricity_annual, 1),
        heating=round(heating_annual, 1),
        food=round(food_annual, 1),
        waste_savings=round(waste_savings, 1),
    )
