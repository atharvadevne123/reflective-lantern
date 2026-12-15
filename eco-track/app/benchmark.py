"""Sustainability benchmarking against country and sector averages."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Annual per-capita CO2 kg benchmarks by region (2024 estimates)
REGIONAL_BENCHMARKS: dict[str, float] = {
    "global_average": 4600,
    "eu_average": 6700,
    "us_average": 14600,
    "uk_average": 5000,
    "india_average": 1900,
    "china_average": 7600,
    "canada_average": 14200,
    "australia_average": 14700,
    "paris_agreement_target": 2000,
    "net_zero_target": 0,
}

# Category-level typical contributions (kg CO2 per year)
CATEGORY_BENCHMARKS: dict[str, float] = {
    "transport_typical": 2200,
    "flights_typical": 500,
    "electricity_typical": 1000,
    "gas_typical": 900,
    "food_typical": 1700,
}


def compare_to_benchmarks(
    predicted_co2_kg: float,
    region: str = "global_average",
) -> dict[str, Any]:
    """Compare a user's CO2 against regional benchmarks.

    Args:
        predicted_co2_kg: The user's estimated annual CO2 footprint in kg.
        region: Key from REGIONAL_BENCHMARKS (defaults to 'global_average').

    Returns:
        Dict with comparison data including absolute and relative differences.
    """
    if region not in REGIONAL_BENCHMARKS:
        logger.warning("Unknown region %s, falling back to global_average", region)
        region = "global_average"

    benchmark = REGIONAL_BENCHMARKS[region]
    diff = predicted_co2_kg - benchmark
    pct_diff = (diff / benchmark * 100) if benchmark > 0 else 0.0
    paris_benchmark = REGIONAL_BENCHMARKS["paris_agreement_target"]

    return {
        "user_co2_kg": round(predicted_co2_kg, 1),
        "region": region,
        "benchmark_co2_kg": benchmark,
        "absolute_diff_kg": round(diff, 1),
        "relative_diff_pct": round(pct_diff, 1),
        "vs_paris_target_kg": round(predicted_co2_kg - paris_benchmark, 1),
        "rating": _rate_vs_benchmark(pct_diff),
        "all_benchmarks": {
            k: round(predicted_co2_kg / v * 100, 1) for k, v in REGIONAL_BENCHMARKS.items() if v > 0
        },
    }


def _rate_vs_benchmark(pct_diff: float) -> str:
    """Return a qualitative rating based on % difference from benchmark."""
    if pct_diff <= -40:
        return "outstanding"
    if pct_diff <= -15:
        return "good"
    if pct_diff <= 15:
        return "average"
    if pct_diff <= 40:
        return "below_average"
    return "poor"


def reduction_pathway(
    current_co2_kg: float,
    target_co2_kg: float = 2000.0,
    years: int = 10,
) -> list[dict[str, Any]]:
    """Generate a year-by-year CO2 reduction pathway.

    Args:
        current_co2_kg: Current annual footprint in kg.
        target_co2_kg: Target footprint in kg (default: Paris Agreement 2000 kg).
        years: Number of years to reach the target.

    Returns:
        List of dicts with 'year', 'target_co2_kg', and 'required_reduction_pct'.
    """
    if years <= 0 or current_co2_kg <= target_co2_kg:
        return []

    pathway = []
    for y in range(1, years + 1):
        progress = y / years
        year_target = current_co2_kg - (current_co2_kg - target_co2_kg) * progress
        reduction_pct = (current_co2_kg - year_target) / current_co2_kg * 100
        pathway.append(
            {
                "year": y,
                "target_co2_kg": round(year_target, 1),
                "required_reduction_pct": round(reduction_pct, 1),
            }
        )
    return pathway
