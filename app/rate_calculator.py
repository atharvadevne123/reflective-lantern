"""Electricity rate and billing calculation utilities.

Provides time-of-use rate lookup, demand charge calculation, and
multi-tier billing computations for energy pricing scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "TierRate",
    "TouRate",
    "RateSchedule",
    "compute_tiered_cost",
    "compute_demand_charge",
    "compute_tou_cost",
]


@dataclass
class TierRate:
    """A single consumption tier with per-kWh rate."""

    limit_kwh: float
    rate_per_kwh: float


@dataclass
class TouRate:
    """Time-of-use rate with on-peak and off-peak rates."""

    on_peak_rate: float
    off_peak_rate: float
    peak_start_hour: int = 9
    peak_end_hour: int = 21

    def rate_for_hour(self, hour: int) -> float:
        """Return the applicable rate for the given hour (0-23)."""
        if self.peak_start_hour <= hour < self.peak_end_hour:
            return self.on_peak_rate
        return self.off_peak_rate


@dataclass
class RateSchedule:
    """Complete billing rate schedule with optional demand charge."""

    name: str
    tiers: list[TierRate] = field(default_factory=list)
    demand_rate: float = 0.0
    fixed_charge: float = 0.0
    taxes_pct: float = 0.0

    def monthly_bill(self, total_kwh: float, peak_kw: float = 0.0) -> dict[str, float]:
        """Calculate a monthly electricity bill.

        Args:
            total_kwh: Total consumption for the billing period.
            peak_kw: Recorded peak demand (kW) for demand charge.

        Returns:
            Dict with energy_charge, demand_charge, fixed_charge, taxes, total.
        """
        energy = compute_tiered_cost(total_kwh, self.tiers)
        demand = compute_demand_charge(peak_kw, self.demand_rate)
        subtotal = energy + demand + self.fixed_charge
        taxes = subtotal * (self.taxes_pct / 100.0)
        return {
            "energy_charge": round(energy, 4),
            "demand_charge": round(demand, 4),
            "fixed_charge": round(self.fixed_charge, 4),
            "taxes": round(taxes, 4),
            "total": round(subtotal + taxes, 4),
        }


def compute_tiered_cost(kwh: float, tiers: list[TierRate]) -> float:
    """Compute cost for *kwh* under a tiered rate structure.

    Args:
        kwh: Total energy consumed.
        tiers: Ordered list of :class:`TierRate` objects; last tier absorbs remainder.

    Returns:
        Total cost in currency units.
    """
    if kwh < 0:
        raise ValueError("kwh must be non-negative")
    if not tiers:
        return 0.0
    cost = 0.0
    remaining = kwh
    prev_limit = 0.0
    for i, tier in enumerate(tiers):
        is_last = i == len(tiers) - 1
        tier_width = tier.limit_kwh - prev_limit
        if is_last:
            cost += remaining * tier.rate_per_kwh
            break
        consumed = min(remaining, tier_width)
        cost += consumed * tier.rate_per_kwh
        remaining -= consumed
        prev_limit = tier.limit_kwh
        if remaining <= 0:
            break
    return cost


def compute_demand_charge(peak_kw: float, rate_per_kw: float) -> float:
    """Compute monthly demand charge.

    Args:
        peak_kw: Maximum demand recorded during the billing period.
        rate_per_kw: Demand charge rate in $/kW.

    Returns:
        Demand charge amount.
    """
    if peak_kw < 0:
        raise ValueError("peak_kw must be non-negative")
    return peak_kw * rate_per_kw


def compute_tou_cost(hourly_kwh: list[float], tou: TouRate) -> dict[str, Any]:
    """Compute cost breakdown for an hourly consumption series under TOU rates.

    Args:
        hourly_kwh: 24-element list of hourly consumption values.
        tou: :class:`TouRate` defining on/off-peak rates and hours.

    Returns:
        Dict with on_peak_kwh, off_peak_kwh, on_peak_cost, off_peak_cost, total_cost.
    """
    if len(hourly_kwh) != 24:
        raise ValueError("hourly_kwh must have exactly 24 elements")
    on_kwh = 0.0
    off_kwh = 0.0
    for hour, kwh in enumerate(hourly_kwh):
        if tou.peak_start_hour <= hour < tou.peak_end_hour:
            on_kwh += kwh
        else:
            off_kwh += kwh
    on_cost = on_kwh * tou.on_peak_rate
    off_cost = off_kwh * tou.off_peak_rate
    return {
        "on_peak_kwh": round(on_kwh, 4),
        "off_peak_kwh": round(off_kwh, 4),
        "on_peak_cost": round(on_cost, 4),
        "off_peak_cost": round(off_cost, 4),
        "total_cost": round(on_cost + off_cost, 4),
    }
