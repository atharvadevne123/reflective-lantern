"""Fuel efficiency calculations for fleet vehicles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FuelMetrics:
    vehicle_id: str
    distance_km: float
    fuel_litres: float
    load_kg: float = 0.0


def litres_per_100km(distance_km: float, fuel_litres: float) -> float:
    """Return fuel consumption in litres per 100 km.

    Args:
        distance_km: Distance driven in kilometres.
        fuel_litres: Fuel used in litres.

    Returns:
        Consumption in L/100 km, or 0.0 when distance_km is not positive.
    """
    if distance_km <= 0:
        return 0.0
    return (fuel_litres / distance_km) * 100.0


def km_per_litre(distance_km: float, fuel_litres: float) -> float:
    """Return fuel economy in kilometres per litre.

    Args:
        distance_km: Distance driven in kilometres.
        fuel_litres: Fuel used in litres.

    Returns:
        Economy in km/L, or 0.0 when fuel_litres is not positive.
    """
    if fuel_litres <= 0:
        return 0.0
    return distance_km / fuel_litres


def efficiency_score(l_per_100km: float, baseline: float = 10.0) -> float:
    """Return a 0–1 efficiency score relative to a baseline consumption.

    Args:
        l_per_100km: Actual fuel consumption in L/100 km.
        baseline: Reference consumption in L/100 km (default 10.0).

    Returns:
        Score clamped to [0, 1]; 1.0 at or below 50% of baseline.
    """
    if baseline <= 0:
        return 0.0
    ratio = l_per_100km / baseline
    return max(0.0, min(1.0, 2.0 - ratio))


def load_adjusted_consumption(
    base_l_per_100km: float, load_kg: float, factor: float = 0.002
) -> float:
    """Return fuel consumption adjusted for cargo load.

    Args:
        base_l_per_100km: Unladen consumption in L/100 km.
        load_kg: Cargo weight in kilograms.
        factor: Consumption increase per kg of load (default 0.002).

    Returns:
        Adjusted consumption in L/100 km.
    """
    return base_l_per_100km * (1 + factor * load_kg)


def fleet_average_efficiency(metrics: list[FuelMetrics]) -> float:
    """Return fleet-wide weighted average fuel consumption in L/100 km.

    Args:
        metrics: Per-vehicle FuelMetrics records.

    Returns:
        Fleet average in L/100 km, or 0.0 when total distance is zero.
    """
    total_distance = sum(m.distance_km for m in metrics)
    total_fuel = sum(m.fuel_litres for m in metrics)
    if total_distance <= 0:
        return 0.0
    return (total_fuel / total_distance) * 100.0


def mpg_to_l_per_100km(mpg: float) -> float:
    """Convert fuel economy from miles per gallon (UK) to litres per 100 km.

    Args:
        mpg: Fuel economy in UK miles per gallon.

    Returns:
        Equivalent consumption in L/100 km, or 0.0 when *mpg* is not positive.
    """
    if mpg <= 0:
        return 0.0
    return 282.481 / mpg


def co2_kg_from_litres(fuel_litres: float, emission_factor: float = 2.31) -> float:
    """Convert a fuel volume to CO2 equivalent mass.

    Args:
        fuel_litres: Volume of fuel consumed in litres.
        emission_factor: kg CO2 per litre (default 2.31 for petrol).

    Returns:
        Estimated CO2 emissions in kilograms.
    """
    return fuel_litres * emission_factor
