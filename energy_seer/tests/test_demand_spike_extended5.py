"""Extended tests for energy_seer demand spike detection."""

from __future__ import annotations

import pytest

from app.demand_spike import (
    detect_spike,
    rolling_spike_count,
    spike_ratio,
    spike_severity,
)

# ---------------------------------------------------------------------------
# detect_spike
# ---------------------------------------------------------------------------


def test_detect_spike_insufficient_data():
    result = detect_spike([1.0, 2.0])
    assert result["method"] == "insufficient_data"
    assert result["spike_count"] == 0


def test_detect_spike_no_spikes():
    normal = [10.0] * 20
    result = detect_spike(normal)
    assert result["spike_count"] == 0


def test_detect_spike_detects_outlier():
    values = [10.0] * 19 + [1000.0]
    result = detect_spike(values)
    assert 19 in result["spike_indices"]


def test_detect_spike_returns_expected_keys():
    result = detect_spike([1.0, 2.0, 3.0, 2.0, 2.5])
    for key in ("spike_indices", "spike_count", "z_threshold", "iqr_upper", "mean", "std"):
        assert key in result


def test_detect_spike_sorted_indices():
    values = [10.0] * 15 + [999.0, 998.0]
    result = detect_spike(values)
    assert result["spike_indices"] == sorted(result["spike_indices"])


def test_detect_spike_custom_threshold():
    values = [10.0] * 15 + [15.0]
    loose = detect_spike(values, z_threshold=0.5)
    strict = detect_spike(values, z_threshold=5.0)
    assert loose["spike_count"] >= strict["spike_count"]


# ---------------------------------------------------------------------------
# spike_severity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "z_mult,expected",
    [
        (3.5, "critical"),
        (2.5, "high"),
        (1.5, "moderate"),
        (0.5, "normal"),
    ],
)
def test_spike_severity_levels(z_mult, expected):
    mean, std, z_threshold = 10.0, 2.0, 1.0
    value = mean + std * z_mult * z_threshold
    assert spike_severity(value, mean, std, z_threshold) == expected


def test_spike_severity_zero_std():
    assert spike_severity(100.0, 10.0, 0.0) == "normal"


def test_spike_severity_below_mean():
    # Negative deviation — absolute z matters
    mean, std = 50.0, 5.0
    value = mean - std * 10  # large negative deviation
    assert spike_severity(value, mean, std, z_threshold=1.0) == "critical"


# ---------------------------------------------------------------------------
# spike_ratio
# ---------------------------------------------------------------------------


def test_spike_ratio_empty():
    assert spike_ratio([]) == 0.0


def test_spike_ratio_single():
    assert spike_ratio([5.0]) == 0.0


def test_spike_ratio_all_normal():
    values = [10.0] * 30
    assert spike_ratio(values) == 0.0


def test_spike_ratio_one_spike():
    values = [10.0] * 29 + [999.0]
    ratio = spike_ratio(values)
    assert 0.0 < ratio <= 1.0


def test_spike_ratio_in_range():
    values = [10.0] * 20 + [1000.0, 1001.0, 999.0]
    ratio = spike_ratio(values)
    assert 0.0 <= ratio <= 1.0


# ---------------------------------------------------------------------------
# rolling_spike_count
# ---------------------------------------------------------------------------


def test_rolling_spike_count_length():
    values = [10.0] * 30
    counts = rolling_spike_count(values, window=10)
    assert len(counts) == 30


def test_rolling_spike_count_no_spikes():
    values = [10.0] * 20
    counts = rolling_spike_count(values)
    assert all(c == 0 for c in counts)


def test_rolling_spike_count_nonnegative():
    values = [10.0] * 15 + [1000.0] * 5
    counts = rolling_spike_count(values, window=8)
    assert all(c >= 0 for c in counts)
