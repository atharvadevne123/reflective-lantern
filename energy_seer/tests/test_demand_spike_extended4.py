"""Fourth extended batch of tests for energy_seer demand spike detection."""

from __future__ import annotations

import pytest

from app.demand_spike import (
    demand_percentile,
    detect_spike,
    smooth_demand,
    spike_severity,
)


class TestDetectSpike:
    def test_insufficient_data_fewer_than_4(self):
        result = detect_spike([1.0, 2.0, 3.0])
        assert result["method"] == "insufficient_data"
        assert result["spike_count"] == 0

    def test_no_spikes_flat_series(self):
        result = detect_spike([10.0] * 10)
        assert result["spike_count"] == 0

    def test_clear_spike_detected(self):
        values = [10.0] * 20 + [100.0]
        result = detect_spike(values)
        assert result["spike_count"] > 0
        assert 20 in result["spike_indices"]

    def test_has_all_expected_keys(self):
        result = detect_spike(list(range(1, 11)))
        assert "spike_indices" in result
        assert "spike_count" in result
        assert "mean" in result
        assert "std" in result

    def test_custom_z_threshold_strict(self):
        values = list(range(1, 20)) + [1000.0]
        result_loose = detect_spike(values, z_threshold=5.0)
        result_strict = detect_spike(values, z_threshold=0.5)
        assert result_strict["spike_count"] >= result_loose["spike_count"]

    def test_spike_indices_sorted(self):
        values = [10.0] * 10 + [100.0, 10.0, 100.0]
        result = detect_spike(values)
        assert result["spike_indices"] == sorted(result["spike_indices"])

    def test_spike_count_matches_indices(self):
        values = [1.0] * 20 + [999.0]
        result = detect_spike(values)
        assert result["spike_count"] == len(result["spike_indices"])


class TestDemandPercentile:
    def test_p50_is_median(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = demand_percentile(values, 50.0)
        assert result == pytest.approx(3.0)

    def test_p100_is_max(self):
        values = [1.0, 2.0, 5.0]
        result = demand_percentile(values, 100.0)
        assert result == pytest.approx(5.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            demand_percentile([])

    def test_zero_percentile_raises(self):
        with pytest.raises(ValueError):
            demand_percentile([1.0, 2.0], 0.0)

    def test_above_100_raises(self):
        with pytest.raises(ValueError):
            demand_percentile([1.0, 2.0], 101.0)

    def test_single_value(self):
        result = demand_percentile([7.0], 50.0)
        assert result == pytest.approx(7.0)

    @pytest.mark.parametrize("p", [25.0, 50.0, 75.0, 95.0, 100.0])
    def test_various_percentiles(self, p):
        values = list(range(1, 101))
        result = demand_percentile([float(v) for v in values], p)
        assert result > 0.0


class TestSmoothDemand:
    def test_empty_raises(self):
        with pytest.raises(ValueError):
            smooth_demand([])

    def test_zero_alpha_raises(self):
        with pytest.raises(ValueError):
            smooth_demand([1.0, 2.0], alpha=0.0)

    def test_above_one_alpha_raises(self):
        with pytest.raises(ValueError):
            smooth_demand([1.0, 2.0], alpha=1.5)

    def test_length_preserved(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = smooth_demand(values)
        assert len(result) == len(values)

    def test_first_element_unchanged(self):
        values = [10.0, 5.0, 3.0]
        result = smooth_demand(values)
        assert result[0] == pytest.approx(10.0)

    def test_alpha_one_no_smoothing(self):
        values = [1.0, 2.0, 3.0]
        result = smooth_demand(values, alpha=1.0)
        assert result == pytest.approx(values)

    def test_smoothed_between_min_max(self):
        values = [1.0, 10.0, 1.0, 10.0]
        result = smooth_demand(values, alpha=0.5)
        assert all(1.0 <= v <= 10.0 for v in result)

    @pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.9, 1.0])
    def test_various_alphas(self, alpha):
        values = [5.0, 10.0, 7.0, 3.0]
        result = smooth_demand(values, alpha=alpha)
        assert len(result) == len(values)
