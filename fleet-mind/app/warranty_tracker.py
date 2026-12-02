"""Warranty tracking for fleet vehicles and components."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass
class WarrantyRecord:
    vehicle_id: str
    component: str
    start_date: date
    expiry_date: date
    max_km: float | None = None
    current_km: float = 0.0

    def is_expired_by_date(self, today: date | None = None) -> bool:
        """Return True if the warranty expiry date has passed.

        Args:
            today: Reference date; defaults to today.
        """
        today = today or date.today()
        return today > self.expiry_date

    def is_expired_by_km(self) -> bool:
        """Return True if the vehicle has exceeded the max_km warranty limit.

        Returns:
            False when no km limit is configured.
        """
        if self.max_km is None:
            return False
        return self.current_km > self.max_km

    def is_expired(self, today: date | None = None) -> bool:
        """Return True if the warranty has expired by date or mileage.

        Args:
            today: Reference date; defaults to today.
        """
        return self.is_expired_by_date(today) or self.is_expired_by_km()

    def days_remaining(self, today: date | None = None) -> int:
        """Return calendar days until expiry (negative when already expired).

        Args:
            today: Reference date; defaults to today.
        """
        today = today or date.today()
        return (self.expiry_date - today).days

    def km_remaining(self) -> float | None:
        """Return kilometres remaining under the warranty limit, or None if unlimited.

        Returns:
            Remaining km clamped to >= 0, or None when max_km is not set.
        """
        if self.max_km is None:
            return None
        return max(0.0, self.max_km - self.current_km)


def expiring_soon(
    records: list[WarrantyRecord],
    within_days: int = 30,
    today: date | None = None,
) -> list[WarrantyRecord]:
    """Return warranty records that will expire within *within_days* days.

    Args:
        records: All warranty records to filter.
        within_days: Look-ahead window in calendar days.
        today: Reference date; defaults to today.

    Returns:
        Active records whose expiry falls within the look-ahead window.
    """
    today = today or date.today()
    return [
        r for r in records if not r.is_expired(today) and r.days_remaining(today) <= within_days
    ]


def active_warranties(
    records: list[WarrantyRecord], today: date | None = None
) -> list[WarrantyRecord]:
    """Return warranty records that have not yet expired.

    Args:
        records: Warranty records to filter.
        today: Reference date; defaults to today.

    Returns:
        Records where is_expired() returns False.
    """
    today = today or date.today()
    return [r for r in records if not r.is_expired(today)]


def warranty_coverage_rate(records: list[WarrantyRecord], today: date | None = None) -> float:
    """Return the fraction of warranty records that are still active.

    Args:
        records: All warranty records for a fleet or component group.
        today: Reference date; defaults to today.

    Returns:
        Ratio in [0, 1]; 0.0 when records is empty.
    """
    if not records:
        return 0.0
    active = len(active_warranties(records, today))
    return active / len(records)
