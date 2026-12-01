"""Lightweight function timing and call-count profiler.

Provides a decorator-based profiler that records per-call latency,
cumulative time, and invocation counts for any callable.  Results
can be reset or exported as a dict for observability pipelines.
"""

from __future__ import annotations

import functools
import logging
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

__all__ = [
    "FunctionProfile",
    "Profiler",
    "profile",
    "get_global_profiler",
]

_GLOBAL_PROFILER: Profiler | None = None


@dataclass
class FunctionProfile:
    """Accumulated timing data for a single function.

    Attributes:
        name: Qualified name of the profiled function.
        call_count: Total number of calls recorded.
        total_ms: Cumulative wall-clock time in milliseconds.
        samples: Individual call durations in ms (capped at 1000 samples).
    """

    name: str
    call_count: int = 0
    total_ms: float = 0.0
    samples: list[float] = field(default_factory=list)

    _MAX_SAMPLES = 1000

    def record(self, elapsed_ms: float) -> None:
        """Record a single call duration.

        Args:
            elapsed_ms: Wall-clock duration in milliseconds.
        """
        self.call_count += 1
        self.total_ms += elapsed_ms
        if len(self.samples) < self._MAX_SAMPLES:
            self.samples.append(elapsed_ms)

    @property
    def mean_ms(self) -> float:
        """Mean call duration in ms (0.0 when no calls)."""
        return self.total_ms / self.call_count if self.call_count > 0 else 0.0

    @property
    def p50_ms(self) -> float:
        """Median call duration in ms (0.0 when no samples)."""
        if not self.samples:
            return 0.0
        return statistics.median(self.samples)

    @property
    def p95_ms(self) -> float:
        """95th-percentile call duration in ms (0.0 when fewer than 20 samples)."""
        if len(self.samples) < 20:
            return 0.0
        sorted_s = sorted(self.samples)
        idx = int(len(sorted_s) * 0.95)
        return sorted_s[min(idx, len(sorted_s) - 1)]

    @property
    def max_ms(self) -> float:
        """Maximum call duration in ms."""
        return max(self.samples) if self.samples else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "call_count": self.call_count,
            "total_ms": round(self.total_ms, 3),
            "mean_ms": round(self.mean_ms, 3),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "max_ms": round(self.max_ms, 3),
        }


class Profiler:
    """Registry of :class:`FunctionProfile` objects for a set of callables."""

    def __init__(self) -> None:
        """Initialise an empty profiler registry."""
        self._profiles: dict[str, FunctionProfile] = {}

    def record(self, name: str, elapsed_ms: float) -> None:
        """Record a call duration for a named function.

        Args:
            name: Function qualified name.
            elapsed_ms: Call duration in milliseconds.
        """
        if name not in self._profiles:
            self._profiles[name] = FunctionProfile(name=name)
        self._profiles[name].record(elapsed_ms)

    def get(self, name: str) -> FunctionProfile | None:
        """Return the profile for *name*, or ``None`` if not found."""
        return self._profiles.get(name)

    def reset(self, name: str | None = None) -> None:
        """Clear recorded data.

        Args:
            name: If given, reset only that function's profile.
                  If ``None``, reset all profiles.
        """
        if name is None:
            self._profiles.clear()
        elif name in self._profiles:
            self._profiles.pop(name)

    def report(self) -> dict[str, Any]:
        """Return all profiles as a serialisable dict keyed by function name."""
        return {k: v.to_dict() for k, v in sorted(self._profiles.items())}

    def top_by_total_time(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the *n* slowest functions by cumulative time.

        Args:
            n: Maximum number of entries to return.

        Returns:
            List of profile dicts sorted by ``total_ms`` descending.
        """
        profiles = sorted(self._profiles.values(), key=lambda p: p.total_ms, reverse=True)
        return [p.to_dict() for p in profiles[:n]]

    def wrap(self, func: F) -> F:
        """Wrap *func* so every call is timed and recorded in this profiler.

        Args:
            func: Callable to instrument.

        Returns:
            Wrapped callable with identical signature.
        """
        name = getattr(func, "__qualname__", getattr(func, "__name__", repr(func)))

        @functools.wraps(func)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            """Call the wrapped function and record its elapsed time in the profiler."""
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                self.record(name, elapsed_ms)

        return _wrapper  # type: ignore[return-value]


def get_global_profiler() -> Profiler:
    """Return (and lazily create) the module-level global :class:`Profiler`."""
    global _GLOBAL_PROFILER
    if _GLOBAL_PROFILER is None:
        _GLOBAL_PROFILER = Profiler()
    return _GLOBAL_PROFILER


def profile(func: F) -> F:
    """Decorator: register *func* with the global profiler.

    Args:
        func: Callable to instrument.

    Returns:
        Wrapped callable that records latency to the global profiler.
    """
    return get_global_profiler().wrap(func)
