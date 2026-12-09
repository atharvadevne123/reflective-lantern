"""Demand-response event management for grid flexibility programs.

Models demand-response (DR) events, calculates curtailment requirements,
and tracks customer participation for grid balancing programs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "DREventType",
    "DREvent",
    "DRParticipant",
    "DRProgram",
    "compute_curtailment_target",
    "dr_event_duration_hours",
    "schedule_dr_event",
]


class DREventType(StrEnum):
    """Classification of a demand-response event by its trigger type."""

    ECONOMIC = "economic"
    EMERGENCY = "emergency"
    CAPACITY = "capacity"


@dataclass
class DREvent:
    """A single demand-response event."""

    event_id: str
    event_type: DREventType
    start_hour: int
    duration_hours: int
    target_reduction_kw: float
    region: str = ""

    @property
    def end_hour(self) -> int:
        """Hour at which the event ends (start_hour + duration_hours)."""
        return self.start_hour + self.duration_hours

    def overlaps(self, other: DREvent) -> bool:
        """Return True if this event overlaps with *other*."""
        return self.start_hour < other.end_hour and other.start_hour < self.end_hour

    def to_dict(self) -> dict[str, Any]:
        """Serialise the DR event to a JSON-compatible dict."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "start_hour": self.start_hour,
            "end_hour": self.end_hour,
            "duration_hours": self.duration_hours,
            "target_reduction_kw": self.target_reduction_kw,
            "region": self.region,
        }


@dataclass
class DRParticipant:
    """A customer enrolled in a demand-response program."""

    customer_id: str
    enrolled: bool = True
    baseline_kw: float = 0.0
    reduction_capability_pct: float = 10.0
    opt_outs: int = 0

    @property
    def capable_reduction_kw(self) -> float:
        """Maximum reduction this participant can deliver."""
        return self.baseline_kw * (self.reduction_capability_pct / 100.0)

    def opt_out(self) -> None:
        """Record an opt-out from a DR event."""
        self.opt_outs += 1

    def to_dict(self) -> dict[str, Any]:
        """Serialise the participant to a JSON-compatible dict."""
        return {
            "customer_id": self.customer_id,
            "enrolled": self.enrolled,
            "baseline_kw": self.baseline_kw,
            "reduction_capability_pct": self.reduction_capability_pct,
            "capable_reduction_kw": round(self.capable_reduction_kw, 4),
            "opt_outs": self.opt_outs,
        }


@dataclass
class DRProgram:
    """Registry of participants and events for a demand-response program."""

    name: str
    participants: list[DRParticipant] = field(default_factory=list)
    events: list[DREvent] = field(default_factory=list)

    def add_participant(self, participant: DRParticipant) -> None:
        """Register a new participant in this program."""
        self.participants.append(participant)

    def add_event(self, event: DREvent) -> None:
        """Add a demand-response event to this program's schedule."""
        self.events.append(event)

    @property
    def enrolled_count(self) -> int:
        """Return the number of currently enrolled participants."""
        return sum(1 for p in self.participants if p.enrolled)

    @property
    def total_capable_reduction_kw(self) -> float:
        """Return the total reduction capability across all enrolled participants."""
        return sum(p.capable_reduction_kw for p in self.participants if p.enrolled)

    def coverage_ratio(self, event: DREvent) -> float:
        """Return ratio of capable reduction to target reduction.

        Returns:
            Ratio >= 1.0 means program can meet the target.
        """
        if event.target_reduction_kw <= 0:
            return 1.0
        return self.total_capable_reduction_kw / event.target_reduction_kw

    def to_dict(self) -> dict[str, Any]:
        """Serialise the program summary to a JSON-compatible dict."""
        return {
            "name": self.name,
            "enrolled_count": self.enrolled_count,
            "total_capable_reduction_kw": round(self.total_capable_reduction_kw, 4),
            "event_count": len(self.events),
        }


def compute_curtailment_target(
    baseline_kwh: float,
    reduction_pct: float,
    duration_hours: float,
) -> float:
    """Compute the kWh curtailment required for a DR event.

    Args:
        baseline_kwh: Expected consumption without DR intervention.
        reduction_pct: Requested percentage reduction (0–100).
        duration_hours: Event duration in hours.

    Returns:
        Target curtailment in kWh.

    Raises:
        ValueError: If reduction_pct is outside [0, 100] or duration is negative.
    """
    if not (0 <= reduction_pct <= 100):
        raise ValueError("reduction_pct must be between 0 and 100")
    if duration_hours < 0:
        raise ValueError("duration_hours must be non-negative")
    hourly_baseline = baseline_kwh / max(duration_hours, 1.0)
    return hourly_baseline * (reduction_pct / 100.0) * duration_hours


def schedule_dr_event(
    event_id: str,
    event_type: DREventType,
    start_hour: int,
    duration_hours: int,
    target_kw: float,
    region: str = "",
) -> DREvent:
    """Create and return a new :class:`DREvent`.

    Args:
        event_id: Unique event identifier.
        event_type: Type of DR event.
        start_hour: Hour of day the event starts (0–23).
        duration_hours: Length of the event in hours.
        target_kw: Required load reduction in kW.
        region: Optional geographic region.

    Returns:
        A :class:`DREvent` instance.
    """
    if not (0 <= start_hour <= 23):
        raise ValueError("start_hour must be 0-23")
    if duration_hours <= 0:
        raise ValueError("duration_hours must be positive")
    return DREvent(
        event_id=event_id,
        event_type=event_type,
        start_hour=start_hour,
        duration_hours=duration_hours,
        target_reduction_kw=target_kw,
        region=region,
    )


def dr_event_duration_hours(event: "DREvent") -> float:
    """Return the duration of a demand-response event in hours.

    A thin accessor that provides a uniform interface regardless of how the
    duration is stored on the event dataclass.

    Args:
        event: A :class:`DREvent` instance.

    Returns:
        Duration in hours (always >= 0).
    """
    return max(0.0, float(event.duration_hours))
