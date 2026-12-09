"""Utility functions shared across Eco-Track modules."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def compute_input_hash(data: dict[str, Any]) -> str:
    """Return a 16-character MD5 hex digest of the canonicalised input dict."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(canonical.encode()).hexdigest()[:16]


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Return numerator / denominator, falling back to *default* on zero division."""
    if denominator == 0:
        return default
    return numerator / denominator


def clamp(value: float, low: float, high: float) -> float:
    """Clamp *value* to the closed interval [*low*, *high*]."""
    return max(low, min(high, value))


def format_co2(kg: float) -> str:
    """Return a human-readable CO₂ string (e.g. '7.3 t' or '842 kg')."""
    if kg >= 1000:
        return f"{kg / 1000:.1f} t CO₂e"
    return f"{kg:.0f} kg CO₂e"


def build_emission_breakdown(
    transport_km: float,
    flight_hours: float,
    electricity_kwh: float,
    natural_gas_m3: float,
    meat_meals_per_week: float,
    dairy_servings_per_day: float,
) -> dict[str, float]:
    """Return annualised emission contributions per category in kg CO₂e."""
    return {
        "transport": round(transport_km * 0.21 * 52, 1),
        "flights": round(flight_hours * 255.0, 1),
        "electricity": round(electricity_kwh * 12 * 0.233, 1),
        "natural_gas": round(natural_gas_m3 * 12 * 1.9, 1),
        "food": round(meat_meals_per_week * 52 * 6.6 + dairy_servings_per_day * 365 * 0.72, 1),
    }
