"""Personalised sustainability recommendations engine for Eco-Track."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Potential CO2 savings per action (kg per year)
REDUCTION_ACTIONS: dict[str, dict[str, Any]] = {
    "switch_to_ev": {
        "category": "transport",
        "description": "Switch to an electric vehicle",
        "co2_saving_kg": 1800,
        "effort": "high",
        "applies_if": lambda a: a.get("transport_km", 0) > 50,
    },
    "reduce_flights": {
        "category": "flights",
        "description": "Replace one flight with train or video call",
        "co2_saving_kg": 500,
        "effort": "medium",
        "applies_if": lambda a: a.get("flight_hours", 0) > 2,
    },
    "green_electricity": {
        "category": "energy",
        "description": "Switch to a 100% renewable electricity tariff",
        "co2_saving_kg": 700,
        "effort": "low",
        "applies_if": lambda a: a.get("electricity_kwh", 0) > 100,
    },
    "improve_insulation": {
        "category": "energy",
        "description": "Improve home insulation to reduce gas heating",
        "co2_saving_kg": 600,
        "effort": "high",
        "applies_if": lambda a: a.get("natural_gas_m3", 0) > 20,
    },
    "reduce_beef": {
        "category": "food",
        "description": "Replace beef meals with plant-based alternatives (3x/week)",
        "co2_saving_kg": 450,
        "effort": "low",
        "applies_if": lambda a: a.get("meat_meals_per_week", 0) >= 3,
    },
    "increase_recycling": {
        "category": "waste",
        "description": "Increase recycling rate to 80%+",
        "co2_saving_kg": 120,
        "effort": "low",
        "applies_if": lambda a: a.get("recycling_rate", 1) < 0.8,
    },
    "use_public_transport": {
        "category": "transport",
        "description": "Use public transport 2 extra days per week",
        "co2_saving_kg": 400,
        "effort": "medium",
        "applies_if": lambda a: a.get("transport_km", 0) > 20,
    },
    "solar_panels": {
        "category": "energy",
        "description": "Install rooftop solar panels",
        "co2_saving_kg": 900,
        "effort": "high",
        "applies_if": lambda a: a.get("electricity_kwh", 0) > 200,
    },
}


@dataclass
class Recommendation:
    """A single personalised CO2 reduction recommendation."""

    action_id: str
    category: str
    description: str
    co2_saving_kg: float
    effort: str
    priority: int = 0
    tags: list[str] = field(default_factory=list)


def get_recommendations(
    activity: dict[str, float],
    max_recommendations: int = 5,
) -> list[dict[str, Any]]:
    """Return personalised CO2 reduction recommendations sorted by impact.

    Args:
        activity: Raw activity dict (same keys as ActivityInput).
        max_recommendations: Maximum number of recommendations to return.

    Returns:
        List of recommendation dicts sorted by co2_saving_kg descending.
    """
    applicable: list[Recommendation] = []
    for action_id, action in REDUCTION_ACTIONS.items():
        try:
            if action["applies_if"](activity):
                applicable.append(
                    Recommendation(
                        action_id=action_id,
                        category=action["category"],
                        description=action["description"],
                        co2_saving_kg=action["co2_saving_kg"],
                        effort=action["effort"],
                    )
                )
        except Exception:  # noqa: BLE001
            logger.exception("Error evaluating action %s", action_id)

    applicable.sort(key=lambda r: r.co2_saving_kg, reverse=True)
    top = applicable[:max_recommendations]

    for i, rec in enumerate(top):
        rec.priority = i + 1

    result = []
    for rec in top:
        result.append(
            {
                "action_id": rec.action_id,
                "category": rec.category,
                "description": rec.description,
                "co2_saving_kg": rec.co2_saving_kg,
                "effort": rec.effort,
                "priority": rec.priority,
            }
        )

    logger.info(
        "Generated %d recommendations for activity profile",
        len(result),
    )
    return result
