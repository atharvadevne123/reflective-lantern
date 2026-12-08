"""Energy budget tracking and variance analysis.

Tracks planned vs actual energy consumption over configurable periods,
computes budget variance, and flags overspend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "BudgetPeriod",
    "BudgetTracker",
    "BudgetVarianceReport",
    "budget_forecast_to_year_end",
    "compute_budget_variance",
]


@dataclass
class BudgetPeriod:
    """A planned energy budget for a named period.

    Attributes:
        label: Human-readable period identifier (e.g. ``"2024-Q1"``).
        budget_kwh: Planned consumption in kWh.
        actual_kwh: Recorded consumption in kWh (initially 0.0).
    """

    label: str
    budget_kwh: float
    actual_kwh: float = 0.0

    def __post_init__(self) -> None:
        """Validate that budget is non-negative."""
        if self.budget_kwh < 0:
            raise ValueError(f"budget_kwh must be non-negative, got {self.budget_kwh}")
        if self.actual_kwh < 0:
            raise ValueError(f"actual_kwh must be non-negative, got {self.actual_kwh}")

    @property
    def variance_kwh(self) -> float:
        """Actual minus budget (positive = overspend)."""
        return round(self.actual_kwh - self.budget_kwh, 6)

    @property
    def variance_pct(self) -> float:
        """Variance as a percentage of budget; 0.0 when budget is zero."""
        if self.budget_kwh == 0:
            return 0.0
        return round((self.variance_kwh / self.budget_kwh) * 100.0, 4)

    @property
    def is_overspend(self) -> bool:
        """True when actual exceeds budget."""
        return self.actual_kwh > self.budget_kwh

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "label": self.label,
            "budget_kwh": round(self.budget_kwh, 4),
            "actual_kwh": round(self.actual_kwh, 4),
            "variance_kwh": self.variance_kwh,
            "variance_pct": self.variance_pct,
            "is_overspend": self.is_overspend,
        }


@dataclass
class BudgetVarianceReport:
    """Summary report across multiple budget periods.

    Attributes:
        periods: Individual period results.
        total_budget_kwh: Sum of all period budgets.
        total_actual_kwh: Sum of all period actuals.
        overspend_periods: Count of periods with overspend.
        overall_variance_pct: Overall variance as % of total budget.
    """

    periods: list[BudgetPeriod]
    total_budget_kwh: float = 0.0
    total_actual_kwh: float = 0.0
    overspend_periods: int = 0
    overall_variance_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "total_budget_kwh": round(self.total_budget_kwh, 4),
            "total_actual_kwh": round(self.total_actual_kwh, 4),
            "total_variance_kwh": round(self.total_actual_kwh - self.total_budget_kwh, 4),
            "overall_variance_pct": round(self.overall_variance_pct, 4),
            "overspend_periods": self.overspend_periods,
            "period_count": len(self.periods),
            "periods": [p.to_dict() for p in self.periods],
        }


class BudgetTracker:
    """Track energy budgets across periods and generate variance reports.

    Args:
        tariff_rate: Electricity tariff in currency/kWh for cost calculations.
    """

    def __init__(self, tariff_rate: float = 0.15) -> None:
        """Initialise the budget tracker with the given electricity tariff rate."""
        self._tariff = tariff_rate
        self._periods: dict[str, BudgetPeriod] = {}

    def add_period(self, label: str, budget_kwh: float) -> BudgetPeriod:
        """Register a new budget period.

        Args:
            label: Unique period identifier.
            budget_kwh: Planned consumption in kWh.

        Returns:
            The newly created :class:`BudgetPeriod`.

        Raises:
            ValueError: If a period with this label already exists.
        """
        if label in self._periods:
            raise ValueError(f"period {label!r} already exists")
        period = BudgetPeriod(label=label, budget_kwh=budget_kwh)
        self._periods[label] = period
        logger.debug("Budget period added: %s (%.1f kWh)", label, budget_kwh)
        return period

    def record_actual(self, label: str, actual_kwh: float) -> BudgetPeriod:
        """Record actual consumption for a period.

        Args:
            label: Period to update.
            actual_kwh: Measured consumption in kWh.

        Returns:
            The updated :class:`BudgetPeriod`.

        Raises:
            KeyError: If the period is not found.
            ValueError: If *actual_kwh* is negative.
        """
        if label not in self._periods:
            raise KeyError(f"period {label!r} not found")
        if actual_kwh < 0:
            raise ValueError(f"actual_kwh must be non-negative, got {actual_kwh}")
        self._periods[label].actual_kwh = actual_kwh
        return self._periods[label]

    def report(self) -> BudgetVarianceReport:
        """Generate a variance report across all registered periods.

        Returns:
            A :class:`BudgetVarianceReport` with per-period and aggregate stats.
        """
        periods = list(self._periods.values())
        total_budget = sum(p.budget_kwh for p in periods)
        total_actual = sum(p.actual_kwh for p in periods)
        overspend = sum(1 for p in periods if p.is_overspend)
        overall_pct = (
            ((total_actual - total_budget) / total_budget * 100.0) if total_budget > 0 else 0.0
        )
        return BudgetVarianceReport(
            periods=periods,
            total_budget_kwh=total_budget,
            total_actual_kwh=total_actual,
            overspend_periods=overspend,
            overall_variance_pct=round(overall_pct, 4),
        )

    @property
    def period_count(self) -> int:
        """Number of registered periods."""
        return len(self._periods)


def compute_budget_variance(
    planned: list[float],
    actual: list[float],
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute period-by-period variance from parallel planned/actual lists.

    Args:
        planned: Planned kWh per period.
        actual: Actual kWh per period.
        labels: Optional period labels.  If ``None``, uses P0, P1, … notation.

    Returns:
        Serialised :class:`BudgetVarianceReport` as a dict.

    Raises:
        ValueError: If *planned* and *actual* have different lengths.
    """
    if len(planned) != len(actual):
        raise ValueError(
            f"planned and actual must have equal length, got {len(planned)} vs {len(actual)}"
        )
    if labels is None:
        labels = [f"P{i}" for i in range(len(planned))]
    tracker = BudgetTracker()
    for label, budget, real in zip(labels, planned, actual, strict=False):
        tracker.add_period(label, budget)
        tracker.record_actual(label, real)
    return tracker.report().to_dict()


def budget_forecast_to_year_end(
    months_elapsed: int,
    actual_kwh_to_date: float,
    annual_budget_kwh: float,
) -> dict[str, float]:
    """Project full-year consumption and variance from partial-year actuals.

    Uses a simple run-rate extrapolation: annualised_kwh = actual * 12 / months.

    Args:
        months_elapsed: Number of complete months recorded (1–12).
        actual_kwh_to_date: Cumulative energy consumption so far in kWh.
        annual_budget_kwh: Full-year energy budget in kWh.

    Returns:
        Dict with keys ``forecast_annual_kwh``, ``remaining_budget_kwh``,
        and ``variance_pct``.

    Raises:
        ValueError: If months_elapsed not in [1, 12], or other values invalid.
    """
    if not (1 <= months_elapsed <= 12):
        raise ValueError("months_elapsed must be between 1 and 12")
    if actual_kwh_to_date < 0:
        raise ValueError("actual_kwh_to_date must be non-negative")
    if annual_budget_kwh <= 0:
        raise ValueError("annual_budget_kwh must be positive")
    forecast = actual_kwh_to_date * 12.0 / months_elapsed
    remaining = annual_budget_kwh - actual_kwh_to_date
    variance_pct = round((forecast - annual_budget_kwh) / annual_budget_kwh * 100.0, 4)
    return {
        "forecast_annual_kwh": round(forecast, 4),
        "remaining_budget_kwh": round(remaining, 4),
        "variance_pct": variance_pct,
    }
