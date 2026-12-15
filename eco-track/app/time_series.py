"""Time-series forecasting utilities for Eco-Track trend analysis."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def compute_rolling_average(values: list[float], window: int = 4) -> list[float | None]:
    """Return a list of rolling averages over *window* observations.

    Positions with insufficient history are returned as None.

    Args:
        values: Time-ordered sequence of measurements.
        window: Look-back window size in periods.

    Returns:
        List of the same length; None for the first (window - 1) positions.
    """
    result: list[float | None] = []
    for i, _ in enumerate(values):
        if i < window - 1:
            result.append(None)
        else:
            avg = sum(values[i - window + 1 : i + 1]) / window
            result.append(round(avg, 4))
    return result


def linear_trend(values: list[float]) -> dict[str, float]:
    """Fit a linear trend to *values* and return slope and intercept.

    Args:
        values: Time-ordered sequence of measurements.

    Returns:
        Dict with 'slope' (change per period) and 'intercept'.

    Raises:
        ValueError: If fewer than 2 values are provided.
    """
    n = len(values)
    if n < 2:
        raise ValueError("Need at least 2 values to compute a trend")
    x = np.arange(n, dtype=float)
    y = np.array(values, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    return {"slope": round(float(slope), 6), "intercept": round(float(intercept), 4)}


def forecast_next_n(values: list[float], n: int = 4) -> list[float]:
    """Forecast the next *n* periods using a linear extrapolation.

    Args:
        values: Historical time series (must have >= 2 observations).
        n: Number of future periods to forecast.

    Returns:
        List of *n* forecasted values.
    """
    if len(values) < 2:
        raise ValueError("Need at least 2 observations for forecasting")
    trend = linear_trend(values)
    last_index = len(values) - 1
    return [round(trend["intercept"] + trend["slope"] * (last_index + i + 1), 4) for i in range(n)]


def anomaly_scores_zscore(values: list[float]) -> list[float]:
    """Return z-scores for each value; high absolute z indicates an anomaly.

    Args:
        values: Sequence of measurements.

    Returns:
        List of z-scores (0.0 for constant sequences).
    """
    arr = np.array(values, dtype=float)
    std = arr.std()
    if std == 0:
        return [0.0] * len(values)
    z = (arr - arr.mean()) / std
    return [round(float(v), 4) for v in z]


def summarise_trend(values: list[float]) -> dict[str, Any]:
    """Return a summary dict describing the trend direction and volatility.

    Args:
        values: Historical time series.

    Returns:
        Dict with 'direction', 'slope', 'mean', 'std', and 'forecast_4'.
    """
    if not values:
        return {}
    mean = round(float(np.mean(values)), 2)
    std = round(float(np.std(values)), 2)
    if len(values) < 2:
        return {"mean": mean, "std": std, "direction": "unknown", "slope": 0.0}
    trend = linear_trend(values)
    direction = (
        "increasing"
        if trend["slope"] > 0.01
        else "decreasing"
        if trend["slope"] < -0.01
        else "stable"
    )
    forecast = forecast_next_n(values, n=4)
    return {
        "mean": mean,
        "std": std,
        "direction": direction,
        "slope": trend["slope"],
        "forecast_4": forecast,
    }
