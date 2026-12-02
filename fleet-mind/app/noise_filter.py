"""Sensor noise filtering for telemetry signals."""

from __future__ import annotations

from collections import deque


def simple_moving_average(values: list[float], window: int = 5) -> list[float]:
    """Return a simple moving average smoothed series.

    Args:
        values: Input time series.
        window: Number of samples in the rolling window.

    Returns:
        List of the same length as *values* with each element replaced by
        the mean of the preceding *window* observations (or fewer at the
        start).
    """
    if not values or window < 1:
        return list(values)
    result: list[float] = []
    buf: deque[float] = deque(maxlen=window)
    for v in values:
        buf.append(v)
        result.append(sum(buf) / len(buf))
    return result


def exponential_moving_average(values: list[float], alpha: float = 0.3) -> list[float]:
    """Return an exponentially weighted moving average series.

    Args:
        values: Input time series.
        alpha: Smoothing factor in (0, 1]; higher values weight recent
            observations more heavily.

    Returns:
        EMA-smoothed list of the same length as *values*.
    """
    if not values:
        return []
    alpha = max(0.0, min(1.0, alpha))
    result = [values[0]]
    for v in values[1:]:
        result.append(alpha * v + (1 - alpha) * result[-1])
    return result


def median_filter(values: list[float], window: int = 3) -> list[float]:
    """Apply a median filter, padding edges by replicating boundary values.

    Args:
        values: Input time series.
        window: Kernel width (uses the median of *window* surrounding samples).

    Returns:
        Filtered list of the same length as *values*.
    """
    if not values or window < 1:
        return list(values)
    half = window // 2
    padded = [values[0]] * half + values + [values[-1]] * half
    result: list[float] = []
    for i in range(len(values)):
        segment = sorted(padded[i : i + window])
        result.append(segment[len(segment) // 2])
    return result


def remove_spikes(values: list[float], z_threshold: float = 3.0) -> list[float]:
    """Replace outlier values with the series mean using Z-score gating.

    Args:
        values: Input time series.
        z_threshold: Values whose absolute Z-score exceeds this are replaced.

    Returns:
        Copy of *values* with outliers replaced by the series mean.
    """
    if len(values) < 2:
        return list(values)
    mu = sum(values) / len(values)
    variance = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    sigma = variance**0.5
    if sigma == 0:
        return list(values)
    return [v if abs(v - mu) / sigma <= z_threshold else mu for v in values]


def clamp_values(values: list[float], lo: float, hi: float) -> list[float]:
    """Clamp each element of *values* to the inclusive range [lo, hi].

    Args:
        values: Input sequence.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        New list with every value constrained to [lo, hi].
    """
    return [max(lo, min(hi, v)) for v in values]
