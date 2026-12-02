"""Request and prediction telemetry counters."""

from __future__ import annotations

from collections import defaultdict

_counters: dict[str, int] = defaultdict(int)


def increment(name: str, amount: int = 1) -> None:
    """Increment counter *name* by *amount*.

    Args:
        name: Counter identifier.
        amount: Value to add (default 1).
    """
    _counters[name] += amount


def get(name: str) -> int:
    """Return the current value of counter *name*.

    Args:
        name: Counter identifier.

    Returns:
        Current counter value, or 0 if the counter has never been set.
    """
    return _counters[name]


def snapshot() -> dict[str, int]:
    """Return a point-in-time copy of all counters.

    Returns:
        A new dict mapping each counter name to its current value.
    """
    return dict(_counters)


def reset(name: str | None = None) -> None:
    """Reset a counter to zero, or clear all counters.

    Args:
        name: Counter to reset; pass None to clear every counter.
    """
    if name:
        _counters[name] = 0
    else:
        _counters.clear()


def increment_by(name: str, amount: int) -> None:
    """Increment counter *name* by *amount*.

    Args:
        name: Counter name.
        amount: Amount to add (must be non-negative).

    Raises:
        ValueError: If *amount* is negative.
    """
    if amount < 0:
        raise ValueError(f"amount must be non-negative, got {amount}")
    _counters[name] += amount


def all_above(threshold: int) -> dict[str, int]:
    """Return all counters whose value exceeds *threshold*.

    Args:
        threshold: Minimum value to include in result.

    Returns:
        Dict of counter name → value for counters above the threshold.
    """
    return {k: v for k, v in _counters.items() if v > threshold}


def top_n(n: int = 5) -> list[tuple[str, int]]:
    """Return the *n* counters with the highest values.

    Args:
        n: Number of top entries to return (default 5).

    Returns:
        List of (name, value) tuples sorted descending by value.
    """
    return sorted(_counters.items(), key=lambda kv: kv[1], reverse=True)[:n]


def counter_exists(name: str) -> bool:
    """Return True if counter *name* has been set at least once.

    Args:
        name: Counter identifier.

    Returns:
        True when the counter key exists in the internal store.
    """
    return name in _counters


def reset_prefix(prefix: str) -> int:
    """Reset all counters whose names start with *prefix*.

    Args:
        prefix: Name prefix to match.

    Returns:
        Number of counters reset.
    """
    to_reset = [k for k in list(_counters.keys()) if k.startswith(prefix)]
    for k in to_reset:
        _counters[k] = 0
    return len(to_reset)


def batch_increment(counts: dict[str, int]) -> None:
    """Increment multiple counters in a single call.

    Args:
        counts: Mapping of counter name to amount to add. Negative amounts
            are silently ignored to avoid accidental decrements.
    """
    for name, amount in counts.items():
        if amount >= 0:
            _counters[name] += amount


def get_many(names: list[str]) -> dict[str, int]:
    """Return current values for a list of counter names.

    Args:
        names: Counter names to look up.

    Returns:
        Dict mapping each name to its current count (0 if never set).
    """
    return {name: _counters[name] for name in names}


__all__ = [
    "all_above",
    "batch_increment",
    "counter_exists",
    "get",
    "get_many",
    "increment",
    "increment_by",
    "reset",
    "reset_prefix",
    "snapshot",
    "top_n",
]
