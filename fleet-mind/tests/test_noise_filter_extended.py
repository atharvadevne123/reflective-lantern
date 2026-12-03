"""Extended tests for fleet-mind app/noise_filter.py."""

from __future__ import annotations

import pytest

from app.noise_filter import (
    clamp_values,
    exponential_moving_average,
    median_filter,
    remove_spikes,
    simple_moving_average,
)


class TestSimpleMovingAverageExtended:
    def test_single_value(self) -> None:
        assert simple_moving_average([42.0], window=3) == pytest.approx([42.0])

    def test_window_larger_than_input(self) -> None:
        values = [1.0, 2.0]
        result = simple_moving_average(values, window=10)
        assert len(result) == len(values)

    def test_monotone_increasing(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = simple_moving_average(values, window=3)
        # SMA of increasing sequence is also increasing after warm-up
        assert result[-1] > result[0]

    def test_window_zero_or_negative_returns_copy(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = simple_moving_average(values, window=0)
        assert result == pytest.approx(values)

    def test_first_value_always_equal(self) -> None:
        values = [7.0, 1.0, 2.0, 3.0]
        result = simple_moving_average(values, window=3)
        assert result[0] == pytest.approx(7.0)

    @pytest.mark.parametrize("window", [1, 3, 5, 10])
    def test_output_len_matches_for_various_windows(self, window: int) -> None:
        values = list(range(1, 11, 1))
        values = [float(v) for v in values]
        assert len(simple_moving_average(values, window)) == len(values)


class TestExponentialMovingAverageExtended:
    def test_alpha_zero_keeps_first(self) -> None:
        values = [1.0, 100.0, 100.0]
        result = exponential_moving_average(values, alpha=0.0)
        assert result[0] == pytest.approx(1.0)

    def test_alpha_one_equals_input(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = exponential_moving_average(values, alpha=1.0)
        assert result == pytest.approx(values)

    def test_alpha_clamped_above_one(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = exponential_moving_average(values, alpha=5.0)
        assert result == pytest.approx(values)

    def test_alpha_clamped_below_zero(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = exponential_moving_average(values, alpha=-1.0)
        assert result[0] == pytest.approx(1.0)

    def test_smoothing_reduces_variance(self) -> None:
        import statistics

        noisy = [0.0, 10.0, 0.0, 10.0, 0.0, 10.0]
        smoothed = exponential_moving_average(noisy, alpha=0.1)
        assert statistics.stdev(smoothed) < statistics.stdev(noisy)


class TestMedianFilterExtended:
    def test_single_value(self) -> None:
        assert median_filter([5.0], window=3) == pytest.approx([5.0])

    def test_window_one_returns_original(self) -> None:
        values = [3.0, 1.0, 4.0, 1.0, 5.0]
        result = median_filter(values, window=1)
        assert result == pytest.approx(values)

    def test_spike_removed(self) -> None:
        values = [1.0, 1.0, 100.0, 1.0, 1.0]
        result = median_filter(values, window=3)
        assert result[2] < 50.0

    def test_empty_input(self) -> None:
        assert median_filter([], window=3) == []

    @pytest.mark.parametrize("size", [3, 5, 7])
    def test_odd_window_sizes(self, size: int) -> None:
        values = [float(i) for i in range(10)]
        result = median_filter(values, window=size)
        assert len(result) == 10


class TestRemoveSpikesExtended:
    def test_empty_input(self) -> None:
        assert remove_spikes([]) == []

    def test_single_value_unchanged(self) -> None:
        assert remove_spikes([5.0]) == pytest.approx([5.0])

    def test_all_same_values_unchanged(self) -> None:
        values = [3.0] * 10
        result = remove_spikes(values, z_threshold=3.0)
        assert result == pytest.approx(values)

    def test_negative_values_handled(self) -> None:
        values = [-1.0, -1.0, -1.0, -100.0, -1.0]
        result = remove_spikes(values, z_threshold=0.5)
        # With a tight threshold, the outlier should be replaced with the mean
        assert result[3] > -50.0

    def test_low_threshold_replaces_more(self) -> None:
        values = [1.0] * 10 + [5.0]
        strict = remove_spikes(values, z_threshold=0.5)
        lenient = remove_spikes(values, z_threshold=5.0)
        strict_changed = sum(1 for s, v in zip(strict, values) if s != v)
        lenient_changed = sum(1 for s, v in zip(lenient, values) if s != v)
        assert strict_changed >= lenient_changed


class TestClampValuesExtended:
    def test_empty_input(self) -> None:
        assert clamp_values([], 0.0, 10.0) == []

    def test_lo_equals_hi(self) -> None:
        result = clamp_values([0.0, 5.0, 10.0], 5.0, 5.0)
        assert all(v == pytest.approx(5.0) for v in result)

    def test_all_at_boundary_unchanged(self) -> None:
        assert clamp_values([0.0, 10.0], 0.0, 10.0) == pytest.approx([0.0, 10.0])

    @pytest.mark.parametrize(
        ("value", "lo", "hi", "expected"),
        [
            (-5.0, 0.0, 10.0, 0.0),
            (15.0, 0.0, 10.0, 10.0),
            (5.0, 0.0, 10.0, 5.0),
        ],
    )
    def test_clamp_cases(self, value: float, lo: float, hi: float, expected: float) -> None:
        assert clamp_values([value], lo, hi) == pytest.approx([expected])
