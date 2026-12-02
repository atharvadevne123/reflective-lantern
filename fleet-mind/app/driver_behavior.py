"""Driver behavior analysis and scoring."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, stdev


@dataclass
class DrivingEvent:
    driver_id: str
    event_type: str
    severity: float
    speed_kmh: float = 0.0


def harsh_event_rate(events: list[DrivingEvent], total_km: float) -> float:
    """Return the rate of harsh driving events per 100 km.

    Args:
        events: List of driving events for a trip or period.
        total_km: Distance driven in kilometres.

    Returns:
        Number of harsh braking, acceleration, or cornering events per 100 km.
        Returns 0.0 when total_km is not positive.
    """
    if total_km <= 0:
        return 0.0
    harsh = [e for e in events if e.event_type in {"harsh_brake", "harsh_accel", "harsh_corner"}]
    return (len(harsh) / total_km) * 100.0


def speeding_fraction(events: list[DrivingEvent], speed_limit_kmh: float) -> float:
    """Return the fraction of events where recorded speed exceeds the limit.

    Args:
        events: List of driving events, each with a speed_kmh attribute.
        speed_limit_kmh: Speed threshold in km/h.

    Returns:
        Ratio in [0, 1]; 0.0 when no events are provided.
    """
    if not events:
        return 0.0
    over = [e for e in events if e.speed_kmh > speed_limit_kmh]
    return len(over) / len(events)


def driver_score(
    events: list[DrivingEvent], total_km: float, speed_limit_kmh: float = 110.0
) -> float:
    """Return a 0–100 safety score for a driver (higher is safer).

    Args:
        events: Driving events for the scoring period.
        total_km: Distance driven in kilometres.
        speed_limit_kmh: Speed limit used to detect speeding events.

    Returns:
        Score clamped to [0, 100]; 100.0 when total_km is not positive.
    """
    if total_km <= 0:
        return 100.0
    her = harsh_event_rate(events, total_km)
    sf = speeding_fraction(events, speed_limit_kmh)
    score = 100.0 - (her * 5.0) - (sf * 30.0)
    return max(0.0, min(100.0, score))


def severity_stats(events: list[DrivingEvent]) -> dict[str, float]:
    """Return descriptive statistics of driving event severities.

    Args:
        events: List of driving events with severity scores.

    Returns:
        Dict with 'mean', 'std', and 'max' severity values.
        Returns zeros dict when no events are provided.
    """
    severities = [e.severity for e in events]
    if not severities:
        return {"mean": 0.0, "std": 0.0, "max": 0.0}
    return {
        "mean": mean(severities),
        "std": stdev(severities) if len(severities) > 1 else 0.0,
        "max": max(severities),
    }


def rank_drivers(driver_scores: dict[str, float]) -> list[tuple[str, float]]:
    """Return drivers ranked from safest (highest score) to riskiest.

    Args:
        driver_scores: Mapping of driver identifier to safety score.

    Returns:
        List of (driver_id, score) tuples in descending score order.
    """
    return sorted(driver_scores.items(), key=lambda x: x[1], reverse=True)
