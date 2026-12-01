"""Smart-meter reading aggregation utilities.

Aggregates raw interval readings (typically 15-minute or 30-minute)
into hourly, daily and monthly summaries with peak/total/average metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "IntervalReading",
    "aggregate_to_hourly",
    "aggregate_to_daily",
    "compute_load_factor",
    "find_peak_interval",
    "interpolate_missing",
]


@dataclass
class IntervalReading:
    """A single interval energy reading."""

    timestamp_hour: int
    timestamp_minute: int
    kwh: float
    meter_id: str = ""

    def __post_init__(self) -> None:
        """Validate timestamp fields after dataclass initialisation."""
        if not (0 <= self.timestamp_hour <= 23):
            raise ValueError(f"hour must be 0-23, got {self.timestamp_hour}")
        if not (0 <= self.timestamp_minute <= 59):
            raise ValueError(f"minute must be 0-59, got {self.timestamp_minute}")
        if self.kwh < 0:
            raise ValueError("kwh must be non-negative")


def aggregate_to_hourly(readings: list[IntervalReading]) -> dict[int, float]:
    """Sum interval readings into hourly totals.

    Args:
        readings: List of :class:`IntervalReading` objects.

    Returns:
        Dict mapping hour (0–23) to total kWh for that hour.
    """
    hourly: dict[int, float] = {}
    for r in readings:
        hourly[r.timestamp_hour] = hourly.get(r.timestamp_hour, 0.0) + r.kwh
    return hourly


def aggregate_to_daily(hourly_kwh: dict[int, float]) -> float:
    """Sum hourly totals to a daily total.

    Args:
        hourly_kwh: Dict mapping hour to kWh.

    Returns:
        Total daily consumption in kWh.
    """
    return sum(hourly_kwh.values())


def compute_load_factor(total_kwh: float, peak_kw: float, hours: int = 24) -> float:
    """Compute load factor (average load / peak load).

    Args:
        total_kwh: Total consumption for the period.
        peak_kw: Maximum demand recorded.
        hours: Number of hours in the period.

    Returns:
        Load factor between 0.0 and 1.0.

    Raises:
        ValueError: If peak_kw is zero or negative.
    """
    if peak_kw <= 0:
        raise ValueError("peak_kw must be positive")
    if hours <= 0:
        raise ValueError("hours must be positive")
    avg_kw = total_kwh / hours
    return min(avg_kw / peak_kw, 1.0)


def find_peak_interval(readings: list[IntervalReading]) -> IntervalReading | None:
    """Return the interval with the highest kWh reading.

    Args:
        readings: List of :class:`IntervalReading` objects.

    Returns:
        The reading with maximum kWh, or ``None`` if the list is empty.
    """
    if not readings:
        return None
    return max(readings, key=lambda r: r.kwh)


def interpolate_missing(hourly_kwh: dict[int, float], hours: int = 24) -> dict[int, float]:
    """Fill gaps in hourly data using linear interpolation.

    Missing hours are filled with the mean of their neighbours.
    Hours at the boundary are filled with the nearest available value.

    Args:
        hourly_kwh: Partial dict mapping hour to kWh (may have missing keys 0–23).
        hours: Total number of hours expected.

    Returns:
        Complete dict with all hours 0 to *hours*-1 filled.
    """
    result: dict[int, float] = {}
    for h in range(hours):
        if h in hourly_kwh:
            result[h] = hourly_kwh[h]
    if not result:
        return {h: 0.0 for h in range(hours)}
    all_known = sorted(result.keys())
    full: dict[int, float] = {}
    for h in range(hours):
        if h in result:
            full[h] = result[h]
        else:
            before = [k for k in all_known if k < h]
            after = [k for k in all_known if k > h]
            if before and after:
                b, a = before[-1], after[0]
                weight = (h - b) / (a - b)
                full[h] = result[b] + weight * (result[a] - result[b])
            elif before:
                full[h] = result[before[-1]]
            else:
                full[h] = result[after[0]]
    return full


def summarize_meter_day(
    readings: list[IntervalReading],
) -> dict[str, Any]:
    """Produce a one-day summary from raw interval readings.

    Args:
        readings: All interval readings for one meter for one day.

    Returns:
        Dict with total_kwh, peak_kwh, mean_kwh_per_interval, interval_count.
    """
    if not readings:
        return {
            "total_kwh": 0.0,
            "peak_kwh": 0.0,
            "mean_kwh_per_interval": 0.0,
            "interval_count": 0,
        }
    total = sum(r.kwh for r in readings)
    peak = max(r.kwh for r in readings)
    return {
        "total_kwh": round(total, 4),
        "peak_kwh": round(peak, 4),
        "mean_kwh_per_interval": round(total / len(readings), 4),
        "interval_count": len(readings),
    }
