"""Z-score and IQR anomaly detection for Sports-Oracle feature monitoring."""

from __future__ import annotations

import numpy as np


def zscore_anomalies(values: list[float], threshold: float = 3.0) -> list[int]:
    """Return indices of values more than ``threshold`` standard deviations from the mean.

    Args:
        values: Time-ordered list of numeric observations.
        threshold: Z-score magnitude that marks a value as anomalous.

    Returns:
        Sorted list of zero-based indices where the z-score exceeds the threshold.
        Returns an empty list when fewer than 3 values are provided.
    """
    if len(values) < 3:
        return []
    arr = np.array(values)
    mean, std = arr.mean(), arr.std()
    if std < 1e-10:
        return []
    zscores = np.abs((arr - mean) / std)
    return [int(i) for i in np.where(zscores > threshold)[0]]


def iqr_anomalies(values: list[float], multiplier: float = 1.5) -> list[int]:
    """Return indices of values outside the Tukey IQR fence.

    Args:
        values: Time-ordered list of numeric observations.
        multiplier: Fence width as a multiple of the IQR (default 1.5 = Tukey rule).

    Returns:
        Sorted list of zero-based indices where values fall outside
        [Q1 - multiplier*IQR, Q3 + multiplier*IQR].
        Returns an empty list when fewer than 4 values are provided.
    """
    if len(values) < 4:
        return []
    arr = np.array(values)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return [int(i) for i in np.where((arr < lower) | (arr > upper))[0]]


def detect_anomalies(
    values: list[float],
    zscore_threshold: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> dict:
    """Run both Z-score and IQR anomaly detection and return a combined report.

    Args:
        values: Time-ordered list of numeric observations.
        zscore_threshold: Z-score magnitude threshold for the z-score detector.
        iqr_multiplier: IQR fence multiplier for the IQR detector.

    Returns:
        Dict with n_samples, n_anomalies, anomaly_indices, anomaly_rate,
        zscore_indices, and iqr_indices fields.
    """
    z_idxs = zscore_anomalies(values, threshold=zscore_threshold)
    iqr_idxs = iqr_anomalies(values, multiplier=iqr_multiplier)
    all_idxs = sorted(set(z_idxs) | set(iqr_idxs))
    return {
        "n_samples": len(values),
        "n_anomalies": len(all_idxs),
        "anomaly_indices": all_idxs,
        "anomaly_rate": round(len(all_idxs) / max(len(values), 1), 4),
        "zscore_indices": z_idxs,
        "iqr_indices": iqr_idxs,
    }
