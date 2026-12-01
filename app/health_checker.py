"""Application health-check framework.

Provides a registry of named health probes (database, model, cache, etc.)
that run on demand and return a structured :class:`HealthReport`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "HealthStatus",
    "CheckResult",
    "HealthReport",
    "HealthChecker",
]


class HealthStatus(StrEnum):
    """Enumeration of possible health probe outcomes."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class CheckResult:
    """Result of a single health probe."""

    name: str
    status: HealthStatus
    message: str = ""
    duration_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "duration_ms": round(self.duration_ms, 3),
            "details": self.details,
        }


CheckFn = Callable[[], CheckResult]


class HealthChecker:
    """Registry of health probes with aggregated reporting."""

    def __init__(self) -> None:
        """Initialise an empty registry of health probes."""
        self._checks: dict[str, CheckFn] = {}

    def register(self, name: str, check_fn: CheckFn) -> None:
        """Register a named health probe.

        Args:
            name: Unique probe identifier.
            check_fn: Callable that returns a :class:`CheckResult`.
        """
        self._checks[name] = check_fn
        logger.debug("Registered health check: %s", name)

    def run(self, name: str) -> CheckResult:
        """Run a single probe by name.

        Args:
            name: Probe to run.

        Returns:
            :class:`CheckResult` with timing data attached.

        Raises:
            KeyError: If probe is not registered.
        """
        if name not in self._checks:
            raise KeyError(f"Health check {name!r} is not registered")
        start = time.perf_counter()
        try:
            result = self._checks[name]()
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return CheckResult(
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=str(exc),
                duration_ms=elapsed,
            )
        result.duration_ms = (time.perf_counter() - start) * 1000.0
        return result

    def run_all(self) -> HealthReport:
        """Run all registered probes and return an aggregated report."""
        results = [self.run(name) for name in sorted(self._checks)]
        return HealthReport(results=results)

    def registered_names(self) -> list[str]:
        """Return sorted list of registered probe names."""
        return sorted(self._checks.keys())


@dataclass
class HealthReport:
    """Aggregate result of running all health probes."""

    results: list[CheckResult] = field(default_factory=list)

    @property
    def overall_status(self) -> HealthStatus:
        """Return the worst status across all check results."""
        if any(r.status == HealthStatus.UNHEALTHY for r in self.results):
            return HealthStatus.UNHEALTHY
        if any(r.status == HealthStatus.DEGRADED for r in self.results):
            return HealthStatus.DEGRADED
        return HealthStatus.HEALTHY

    @property
    def healthy_count(self) -> int:
        """Return the number of checks with HEALTHY status."""
        return sum(1 for r in self.results if r.status == HealthStatus.HEALTHY)

    @property
    def unhealthy_count(self) -> int:
        """Return the number of checks with UNHEALTHY status."""
        return sum(1 for r in self.results if r.status == HealthStatus.UNHEALTHY)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report to a JSON-compatible dict."""
        return {
            "overall_status": self.overall_status.value,
            "healthy_count": self.healthy_count,
            "unhealthy_count": self.unhealthy_count,
            "checks": [r.to_dict() for r in self.results],
        }
