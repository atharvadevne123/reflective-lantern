"""Lightweight mathematical utility functions for energy analytics."""

from __future__ import annotations

import math

__all__ = [
    "clamp",
    "geometric_mean",
    "harmonic_mean",
    "is_close",
    "linear_interpolate",
    "log_base",
    "moving_average",
    "normalize",
    "percent_change",
    "round_to_decimals",
    "safe_divide",
    "safe_sqrt",
    "variance",
    "stddev",
    "weighted_average",
]


def clamp(value: float, low: float, high: float) -> float:
    """Return *value* bounded to the closed interval [*low*, *high*].

    Args:
        value: The value to clamp.
        low: Lower bound (inclusive).
        high: Upper bound (inclusive).

    Returns:
        *value* if within bounds, otherwise the nearest bound.

    Raises:
        ValueError: If *low* > *high*.
    """
    if low > high:
        raise ValueError(f"low ({low}) must not exceed high ({high})")
    return max(low, min(high, value))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide *numerator* by *denominator*, returning *default* on zero division.

    Args:
        numerator: The dividend.
        denominator: The divisor.
        default: Value to return when *denominator* is zero. Defaults to 0.0.

    Returns:
        The quotient, or *default* when *denominator* is zero.
    """
    if denominator == 0.0:
        return default
    return numerator / denominator


def percent_change(old: float, new: float) -> float:
    """Return the percentage change from *old* to *new*.

    Args:
        old: The baseline value.
        new: The new value to compare against *old*.

    Returns:
        Percentage change as a float (e.g. 10.0 means +10 %).
        Returns 0.0 when *old* is zero to avoid ZeroDivisionError.
    """
    if old == 0.0:
        return 0.0
    return ((new - old) / abs(old)) * 100.0


def round_to_decimals(value: float, decimals: int = 2) -> float:
    """Round *value* to *decimals* decimal places.

    Args:
        value: The float to round.
        decimals: Number of decimal places. Defaults to 2.

    Returns:
        Rounded float value.
    """
    return round(value, decimals)


def linear_interpolate(x0: float, y0: float, x1: float, y1: float, x: float) -> float:
    """Return y at *x* via linear interpolation between (x0, y0) and (x1, y1).

    Args:
        x0: x coordinate of the first point.
        y0: y coordinate of the first point.
        x1: x coordinate of the second point.
        y1: y coordinate of the second point.
        x: The x value to interpolate at.

    Returns:
        Interpolated y value. Returns *y0* when *x0* == *x1*.
    """
    if x0 == x1:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def moving_average(values: list[float], window: int) -> list[float]:
    """Return the simple moving average of *values* with the given *window* size.

    Pads the head with the first available average until enough data exists.

    Args:
        values: Time-ordered list of numeric values.
        window: Number of points to average over. Must be >= 1.

    Returns:
        List of the same length as *values* with moving averages.

    Raises:
        ValueError: If *window* < 1 or *values* is empty.
    """
    if not values:
        raise ValueError("values must not be empty")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    result: list[float] = []
    for i, _ in enumerate(values):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        result.append(sum(chunk) / len(chunk))
    return result


def is_close(a: float, b: float, rel_tol: float = 1e-9, abs_tol: float = 0.0) -> bool:
    """Return True if *a* and *b* are close within the given tolerances.

    Thin wrapper around :func:`math.isclose` with the same signature.

    Args:
        a: First value.
        b: Second value.
        rel_tol: Relative tolerance. Defaults to 1e-9.
        abs_tol: Absolute tolerance. Defaults to 0.0.

    Returns:
        True if the values are considered equal within tolerance.
    """
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def geometric_mean(values: list[float]) -> float:
    """Return the geometric mean of *values* (all must be positive).

    Args:
        values: Non-empty list of strictly positive numbers.

    Returns:
        Geometric mean as a float.

    Raises:
        ValueError: If *values* is empty or any value is non-positive.
    """
    if not values:
        raise ValueError("values must not be empty")
    if any(v <= 0 for v in values):
        raise ValueError("All values must be strictly positive")
    n = len(values)
    if n == 1:
        return values[0]
    return math.exp(sum(math.log(v) for v in values) / n)


def harmonic_mean(values: list[float]) -> float:
    """Return the harmonic mean of *values* (all must be non-zero).

    Args:
        values: Non-empty list of non-zero numbers.

    Returns:
        Harmonic mean as a float.

    Raises:
        ValueError: If *values* is empty or any value is zero.
    """
    if not values:
        raise ValueError("values must not be empty")
    if any(v == 0 for v in values):
        raise ValueError("All values must be non-zero for harmonic mean")
    return len(values) / sum(1.0 / v for v in values)


def normalize(values: list[float], low: float = 0.0, high: float = 1.0) -> list[float]:
    """Rescale *values* to the interval [*low*, *high*] (min-max normalization).

    Args:
        values: Non-empty list of numeric values.
        low: Target minimum. Defaults to 0.0.
        high: Target maximum. Defaults to 1.0.

    Returns:
        Rescaled list; all *low* when min == max.

    Raises:
        ValueError: If *values* is empty or *low* >= *high*.
    """
    if not values:
        raise ValueError("values must not be empty")
    if low >= high:
        raise ValueError(f"low ({low}) must be less than high ({high})")
    v_min, v_max = min(values), max(values)
    if v_min == v_max:
        return [low] * len(values)
    span_in = v_max - v_min
    span_out = high - low
    return [low + (v - v_min) / span_in * span_out for v in values]


def safe_sqrt(value: float) -> float:
    """Return the square root of *value*, returning 0.0 for negative inputs.

    Args:
        value: Input value.

    Returns:
        Square root of *value*, or 0.0 if *value* is negative.
    """
    if value < 0:
        return 0.0
    return math.sqrt(value)


def log_base(value: float, base: float = 10.0) -> float:
    """Return the logarithm of *value* in the given *base*.

    Args:
        value: Positive number to take the log of.
        base: Logarithm base. Defaults to 10.0.

    Returns:
        log_{base}(value).

    Raises:
        ValueError: If *value* <= 0 or *base* <= 0 or *base* == 1.
    """
    if value <= 0:
        raise ValueError(f"value must be positive, got {value}")
    if base <= 0 or base == 1:
        raise ValueError(f"base must be positive and != 1, got {base}")
    return math.log(value) / math.log(base)


def variance(values: list[float], population: bool = True) -> float:
    """Return the variance of *values*.

    Args:
        values: Non-empty list of numeric values.
        population: If True (default) compute population variance; otherwise sample variance.

    Returns:
        Variance as a float.

    Raises:
        ValueError: If *values* is empty, or sample variance requested with fewer than 2 items.
    """
    if not values:
        raise ValueError("values must not be empty")
    n = len(values)
    if not population and n < 2:
        raise ValueError("sample variance requires at least 2 values")
    mean = sum(values) / n
    total = sum((v - mean) ** 2 for v in values)
    divisor = n if population else n - 1
    return total / divisor


def stddev(values: list[float], population: bool = True) -> float:
    """Return the standard deviation of *values*.

    Args:
        values: Non-empty list of numeric values.
        population: If True (default) compute population std; otherwise sample std.

    Returns:
        Standard deviation as a float.

    Raises:
        ValueError: If *values* is empty, or sample std requested with fewer than 2 items.
    """
    return math.sqrt(variance(values, population=population))


def weighted_average(values: list[float], weights: list[float]) -> float:
    """Return the weighted average of *values* using *weights*.

    Args:
        values: Numeric values.
        weights: Non-negative weights aligned with *values*.

    Returns:
        sum(v * w) / sum(w).

    Raises:
        ValueError: If lists differ in length, are empty, or weights sum to zero.
    """
    if len(values) != len(weights):
        raise ValueError("values and weights must have equal length")
    if not values:
        raise ValueError("values must not be empty")
    total_weight = sum(weights)
    if total_weight == 0:
        raise ValueError("weights must not sum to zero")
    return sum(v * w for v, w in zip(values, weights, strict=True)) / total_weight
