"""Rolling and tumbling time-window aggregations for energy metrics.

Provides memory-efficient sliding-window statistics (mean, sum, min, max,
std) over arbitrary numeric sequences without requiring pandas or numpy.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "WindowStats",
    "SlidingWindow",
    "TumblingWindow",
    "rolling_aggregate",
]


@dataclass
class WindowStats:
    """Statistical summary for a single window.

    Attributes:
        window_index: Zero-based window sequence number.
        count: Number of observations in the window.
        total: Sum of all values.
        mean: Arithmetic mean.
        minimum: Minimum value.
        maximum: Maximum value.
        std: Population standard deviation.
    """

    window_index: int
    count: int
    total: float
    mean: float
    minimum: float
    maximum: float
    std: float

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "window_index": self.window_index,
            "count": self.count,
            "total": round(self.total, 6),
            "mean": round(self.mean, 6),
            "minimum": round(self.minimum, 6),
            "maximum": round(self.maximum, 6),
            "std": round(self.std, 6),
        }


def _compute_stats(values: list[float], window_index: int = 0) -> WindowStats:
    """Compute statistics for a list of values."""
    n = len(values)
    if n == 0:
        return WindowStats(
            window_index=window_index,
            count=0,
            total=0.0,
            mean=0.0,
            minimum=0.0,
            maximum=0.0,
            std=0.0,
        )
    total = sum(values)
    mean = total / n
    minimum = min(values)
    maximum = max(values)
    variance = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(variance)
    return WindowStats(
        window_index=window_index,
        count=n,
        total=total,
        mean=mean,
        minimum=minimum,
        maximum=maximum,
        std=std,
    )


class SlidingWindow:
    """Compute running statistics over a fixed-size sliding window.

    At each step the oldest value is evicted and the newest is added,
    yielding a :class:`WindowStats` object per observation.

    Args:
        size: Number of observations to keep in the window.  Must be >= 1.

    Raises:
        ValueError: If *size* is less than 1.
    """

    def __init__(self, size: int) -> None:
        """Initialise the rolling window with the given fixed buffer size."""
        if size < 1:
            raise ValueError(f"window size must be >= 1, got {size}")
        self._size = size
        self._buf: deque[float] = deque(maxlen=size)
        self._index = 0

    @property
    def current_size(self) -> int:
        """Current number of observations in the buffer."""
        return len(self._buf)

    def push(self, value: float) -> WindowStats:
        """Add a value and return statistics for the current window.

        Args:
            value: Numeric observation to add.

        Returns:
            :class:`WindowStats` computed over the current window.
        """
        self._buf.append(value)
        stats = _compute_stats(list(self._buf), window_index=self._index)
        self._index += 1
        return stats

    def push_all(self, values: list[float]) -> list[WindowStats]:
        """Push a sequence of values and return a stats object per value.

        Args:
            values: Ordered sequence of observations.

        Returns:
            One :class:`WindowStats` per input value.
        """
        return [self.push(v) for v in values]

    def reset(self) -> None:
        """Clear the internal buffer and reset the index."""
        self._buf.clear()
        self._index = 0


class TumblingWindow:
    """Accumulate observations into non-overlapping fixed-size windows.

    When the buffer reaches *size* observations a :class:`WindowStats` is
    emitted and the buffer is cleared.  Remaining observations in an
    incomplete window can be flushed with :meth:`flush`.

    Args:
        size: Number of observations per window.  Must be >= 1.
    """

    def __init__(self, size: int) -> None:
        """Initialise the tumbling window with the given fixed window size."""
        if size < 1:
            raise ValueError(f"window size must be >= 1, got {size}")
        self._size = size
        self._buf: list[float] = []
        self._index = 0

    def push(self, value: float) -> WindowStats | None:
        """Add a value; return a :class:`WindowStats` when a window is complete.

        Args:
            value: Numeric observation.

        Returns:
            :class:`WindowStats` when the window is full, else ``None``.
        """
        self._buf.append(value)
        if len(self._buf) >= self._size:
            stats = _compute_stats(self._buf, window_index=self._index)
            self._buf = []
            self._index += 1
            return stats
        return None

    def push_all(self, values: list[float]) -> list[WindowStats]:
        """Push many values and collect any completed windows.

        Args:
            values: Ordered sequence of observations.

        Returns:
            List of :class:`WindowStats` for each completed window.
        """
        results: list[WindowStats] = []
        for v in values:
            result = self.push(v)
            if result is not None:
                results.append(result)
        return results

    def flush(self) -> WindowStats | None:
        """Emit stats for any remaining observations and clear the buffer.

        Returns:
            :class:`WindowStats` if there are buffered observations, else ``None``.
        """
        if not self._buf:
            return None
        stats = _compute_stats(self._buf, window_index=self._index)
        self._buf = []
        self._index += 1
        return stats


def rolling_aggregate(
    values: list[float],
    window_size: int,
    step: int = 1,
) -> list[dict[str, Any]]:
    """Compute rolling window statistics as a list of serialisable dicts.

    Args:
        values: Input sequence of numeric observations.
        window_size: Number of observations in each window.
        step: Stride between consecutive windows.  Must be >= 1.

    Returns:
        List of :class:`WindowStats` dicts, one per window position.

    Raises:
        ValueError: If *window_size* or *step* is invalid.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    results: list[dict[str, Any]] = []
    n = len(values)
    for idx, start in enumerate(range(0, n - window_size + 1, step)):
        window = values[start : start + window_size]
        stats = _compute_stats(window, window_index=idx)
        results.append(stats.to_dict())

    logger.debug(
        "rolling_aggregate: %d windows from %d values (size=%d, step=%d)",
        len(results),
        n,
        window_size,
        step,
    )
    return results
