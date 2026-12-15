"""Further extended demand spike detection tests for Energy-Seer."""

from __future__ import annotations

import pytest

from app.demand_spike import detect_spike


def test_detect_spike_insufficient_data_two_values():
    result = detect_spike([100.0, 200.0])
    assert result["method"] == "insufficient_data"
    assert result["spike_count"] == 0


def test_detect_spike_insufficient_data_three_values():
    result = detect_spike([100.0, 110.0, 120.0])
    assert result["method"] == "insufficient_data"


def test_detect_spike_minimum_valid_input():
    result = detect_spike([100.0, 110.0, 105.0, 108.0])
    assert "spike_count" in result
    assert isinstance(result["spike_count"], int)


def test_detect_spike_no_spikes_uniform():
    values = [100.0] * 20
    result = detect_spike(values)
    assert result["spike_count"] == 0


def test_detect_spike_obvious_spike():
    values = [100.0] * 19 + [5000.0]
    result = detect_spike(values)
    assert result["spike_count"] >= 1
    assert 19 in result["spike_indices"]


def test_detect_spike_returns_dict():
    result = detect_spike([100.0, 110.0, 105.0, 108.0, 102.0])
    assert isinstance(result, dict)


def test_detect_spike_has_required_keys():
    result = detect_spike([100.0, 110.0, 105.0, 108.0, 102.0])
    for key in ["spike_indices", "spike_count", "mean", "std"]:
        assert key in result, f"Missing key: {key}"


def test_detect_spike_indices_are_list():
    result = detect_spike([100.0, 110.0, 105.0, 108.0, 102.0])
    assert isinstance(result["spike_indices"], list)


def test_detect_spike_mean_matches_input():
    import numpy as np

    values = [100.0, 110.0, 120.0, 90.0, 95.0]
    result = detect_spike(values)
    assert abs(result["mean"] - float(np.mean(values))) < 0.01


def test_detect_spike_multiple_spikes():
    values = [100.0] * 15 + [5000.0, 100.0, 100.0, 4800.0, 100.0]
    result = detect_spike(values)
    assert result["spike_count"] >= 2


def test_detect_spike_z_threshold_effect():
    values = [100.0] * 18 + [150.0, 200.0]
    result_strict = detect_spike(values, z_threshold=0.5)
    result_loose = detect_spike(values, z_threshold=10.0)
    assert result_strict["spike_count"] >= result_loose["spike_count"]


@pytest.mark.parametrize(
    "outlier_value,expected_spike",
    [
        (500.0, True),
        (1000.0, True),
        (105.0, False),
    ],
)
def test_detect_spike_parametrized(outlier_value, expected_spike):
    values = [100.0] * 19 + [outlier_value]
    result = detect_spike(values)
    if expected_spike:
        assert result["spike_count"] >= 1
    else:
        assert result["spike_count"] == 0
