"""Forecast ensemble combination utilities.

Combines multiple point forecasts into a single prediction using
weighted averaging, median ensemble, or simple mean strategies.
"""

from __future__ import annotations

import statistics
from typing import Any

__all__ = [
    "ForecastSource",
    "combine_forecasts",
    "weighted_average_forecast",
    "median_ensemble",
    "trim_outlier_forecasts",
]


class ForecastSource:
    """A named forecast series with an optional weight."""

    def __init__(self, name: str, values: list[float], weight: float = 1.0) -> None:
        """Initialise a forecast source with a name, values and optional blending weight."""
        if weight < 0:
            raise ValueError("weight must be non-negative")
        if not values:
            raise ValueError("values must be non-empty")
        self.name = name
        self.values = values
        self.weight = weight

    def to_dict(self) -> dict[str, Any]:
        """Serialise metadata (name, weight, length) to a JSON-compatible dict."""
        return {
            "name": self.name,
            "weight": self.weight,
            "length": len(self.values),
        }


def combine_forecasts(sources: list[ForecastSource], strategy: str = "mean") -> list[float]:
    """Combine multiple forecast series into a single series.

    Args:
        sources: List of :class:`ForecastSource` objects.
        strategy: One of ``'mean'``, ``'median'``, ``'weighted'``.

    Returns:
        Combined forecast as a list of floats.

    Raises:
        ValueError: If sources have mismatched lengths or unknown strategy.
    """
    if not sources:
        return []
    lengths = {len(s.values) for s in sources}
    if len(lengths) > 1:
        raise ValueError("All forecast sources must have the same length")
    n = len(sources[0].values)
    if strategy == "mean":
        return [sum(s.values[i] for s in sources) / len(sources) for i in range(n)]
    if strategy == "median":
        return median_ensemble([s.values for s in sources])
    if strategy == "weighted":
        return weighted_average_forecast(sources)
    raise ValueError(f"Unknown combination strategy: {strategy!r}")


def weighted_average_forecast(sources: list[ForecastSource]) -> list[float]:
    """Compute a weighted average across forecast sources.

    Args:
        sources: Sources to combine; each has a `.weight` attribute.

    Returns:
        Weighted average series.

    Raises:
        ValueError: If total weight is zero or sources have mismatched lengths.
    """
    if not sources:
        return []
    lengths = {len(s.values) for s in sources}
    if len(lengths) > 1:
        raise ValueError("All forecast sources must have the same length")
    total_weight = sum(s.weight for s in sources)
    if total_weight == 0:
        raise ValueError("Total weight must be non-zero")
    n = len(sources[0].values)
    return [sum(s.values[i] * s.weight for s in sources) / total_weight for i in range(n)]


def median_ensemble(series: list[list[float]]) -> list[float]:
    """Return the element-wise median of multiple forecast series.

    Args:
        series: List of equal-length forecast lists.

    Returns:
        Element-wise median series.

    Raises:
        ValueError: If series have mismatched lengths.
    """
    if not series:
        return []
    n = len(series[0])
    if any(len(s) != n for s in series):
        raise ValueError("All series must have the same length")
    return [statistics.median(s[i] for s in series) for i in range(n)]


def trim_outlier_forecasts(
    sources: list[ForecastSource],
    lower_pct: float = 10.0,
    upper_pct: float = 90.0,
) -> list[ForecastSource]:
    """Remove sources whose mean value falls outside the given percentile range.

    Args:
        sources: Forecast sources to filter.
        lower_pct: Lower percentile threshold (0–100).
        upper_pct: Upper percentile threshold (0–100).

    Returns:
        Filtered list of :class:`ForecastSource` objects.
    """
    if not sources:
        return []
    means = sorted(sum(s.values) / len(s.values) for s in sources)
    n = len(means)
    lo_idx = int(n * lower_pct / 100.0)
    hi_idx = int(n * upper_pct / 100.0)
    lo_val = means[min(lo_idx, n - 1)]
    hi_val = means[min(hi_idx, n - 1)]
    return [s for s in sources if lo_val <= (sum(s.values) / len(s.values)) <= hi_val]
