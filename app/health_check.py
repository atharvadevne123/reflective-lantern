"""Composable health-check framework for readiness and liveness probes.

Allows registering named checks, running them in sequence, and aggregating
results into an overall status suitable for /health endpoints.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

__all__ = [
    "CheckRegistry",
    "CheckResult",
    "HealthRegistry",
    "HealthStatus",
    "check",
    "run_check",
]


@dataclass
class CheckResult:
    """Outcome of a single health check."""

    name: str
    healthy: bool
    message: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class HealthStatus:
    """Aggregated health report."""

    healthy: bool
    results: list[CheckResult]

    @property
    def checks(self) -> list[CheckResult]:
        """Alias for :attr:`results` for backward compatibility."""
        return self.results

    @property
    def failed(self) -> list[CheckResult]:
        """Return only the failing checks.

        Returns:
            Subset of :attr:`results` where ``healthy`` is ``False``.
        """
        return [r for r in self.results if not r.healthy]


CheckFn = Callable[[], CheckResult]


class HealthRegistry:
    """Registry that runs named health checks and aggregates results."""

    def __init__(self) -> None:
        """Initialise an empty health registry."""
        self._checks: dict[str, CheckFn] = {}

    def register(self, name: str, fn: CheckFn) -> None:
        """Register *fn* under *name*.

        Args:
            name: Unique identifier for this check; overwrites any existing
                check registered under the same name.
            fn: Zero-argument callable that returns a :class:`CheckResult`.
        """
        self._checks[name] = fn

    def unregister(self, name: str) -> None:
        """Remove the check registered under *name*.

        Args:
            name: Identifier of the check to remove. No-ops if not registered.
        """
        self._checks.pop(name, None)

    def run(self) -> HealthStatus:
        """Execute all registered checks and return an aggregated status.

        Returns:
            :class:`HealthStatus` whose *healthy* flag is ``True`` only when
            every check passes. Failing checks are captured rather than raised.
        """
        results: list[CheckResult] = []
        for name, fn in self._checks.items():
            try:
                result = fn()
            except Exception:
                result = CheckResult(
                    name=name,
                    healthy=False,
                    message=traceback.format_exc(limit=3),
                )
            results.append(result)
        overall = all(r.healthy for r in results)
        return HealthStatus(healthy=overall, results=results)

    def __len__(self) -> int:
        """Return the number of registered checks."""
        return len(self._checks)


_default_registry = HealthRegistry()


def check(name: str, registry: HealthRegistry | None = None) -> Callable[[CheckFn], CheckFn]:
    """Decorator that registers a function as a named health check.

    Args:
        name: Display name for the check.
        registry: Registry to register with; defaults to the module-level
            ``_default_registry``.

    Returns:
        Decorator that registers the wrapped function and returns it unchanged.
    """
    reg = _default_registry if registry is None else registry

    def decorator(fn: CheckFn) -> CheckFn:
        """Register *fn* and return it unchanged."""
        reg.register(name, fn)
        return fn

    return decorator


def run_default() -> HealthStatus:
    """Run all checks registered in the module-level default registry.

    Returns:
        :class:`HealthStatus` aggregating every check in :data:`_default_registry`.
    """
    return _default_registry.run()


def registered_check_names() -> list[str]:
    """Return sorted names of all checks in the default registry.

    Returns:
        List of check names in alphabetical order.
    """
    return sorted(_default_registry._checks)


def run_check(name: str, fn: CheckFn) -> CheckResult:
    """Run a single ad-hoc check without registering it.

    Args:
        name: Display name for the check result.
        fn: Zero-argument callable returning a :class:`CheckResult`.

    Returns:
        The :class:`CheckResult` produced by *fn*, or a failure result
        if *fn* raises an exception.
    """
    import traceback

    try:
        return fn()
    except Exception:  # noqa: BLE001
        return CheckResult(
            name=name,
            healthy=False,
            message=traceback.format_exc(limit=3),
        )


CheckRegistry = HealthRegistry
