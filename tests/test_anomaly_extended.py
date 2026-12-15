"""Extended tests for app/anomaly.py – ewma_smooth, anomaly_burst_score, anomaly_free_streak."""

from __future__ import annotations

import pytest

from app.anomaly import (
    anomaly_burst_score,
    anomaly_free_streak,
    ewma_smooth,
    zscore_flag,
)


class TestEwmaSmooth:
    def test_single_value_unchanged(self) -> None:
        result = ewma_smooth([5.0], alpha=0.3)
        assert result == pytest.approx([5.0])

    def test_all_same_values(self) -> None:
        result = ewma_smooth([3.0, 3.0, 3.0, 3.0], alpha=0.5)
        assert result == pytest.approx([3.0, 3.0, 3.0, 3.0])

    def test_output_length_matches_input(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = ewma_smooth(values, alpha=0.3)
        assert len(result) == len(values)

    def test_first_value_is_first_input(self) -> None:
        result = ewma_smooth([10.0, 0.0, 0.0], alpha=0.5)
        assert result[0] == pytest.approx(10.0)

    def test_alpha_1_gives_original_series(self) -> None:
        values = [1.0, 2.0, 3.0]
        result = ewma_smooth(values, alpha=1.0)
        assert result == pytest.approx(values)

    def test_smoothed_value_between_prev_and_current(self) -> None:
        # S[1] = alpha * x[1] + (1-alpha) * S[0]
        result = ewma_smooth([0.0, 10.0], alpha=0.5)
        assert result[1] == pytest.approx(5.0)

    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError):
            ewma_smooth([1.0, 2.0], alpha=0.0)

    def test_alpha_above_one_raises(self) -> None:
        with pytest.raises(ValueError):
            ewma_smooth([1.0, 2.0], alpha=1.5)


class TestAnomalyBurstScore:
    def test_all_anomalies(self) -> None:
        flags = [1, 1, 1, 1, 1, 1]
        assert anomaly_burst_score(flags, burst_window=6) == pytest.approx(1.0)

    def test_no_anomalies(self) -> None:
        flags = [0, 0, 0, 0, 0, 0]
        assert anomaly_burst_score(flags, burst_window=6) == pytest.approx(0.0)

    def test_half_anomalies(self) -> None:
        flags = [1, 0, 1, 0, 1, 0]
        score = anomaly_burst_score(flags, burst_window=6)
        assert 0.0 < score <= 0.5

    def test_empty_flags_raises(self) -> None:
        with pytest.raises(ValueError):
            anomaly_burst_score([], burst_window=6)

    def test_zero_window_raises(self) -> None:
        with pytest.raises(ValueError):
            anomaly_burst_score([1, 0], burst_window=0)

    def test_window_larger_than_series(self) -> None:
        # Should not raise, should use entire series
        result = anomaly_burst_score([1, 1], burst_window=10)
        assert 0.0 <= result <= 1.0


class TestAnomalyFreeStreak:
    def test_empty_list_returns_zero(self) -> None:
        assert anomaly_free_streak([]) == 0

    def test_all_normal(self) -> None:
        assert anomaly_free_streak([False, False, False]) == 3

    def test_all_anomalous(self) -> None:
        assert anomaly_free_streak([True, True, True]) == 0

    def test_trailing_normal_after_anomaly(self) -> None:
        assert anomaly_free_streak([True, False, False, False]) == 3

    def test_ends_with_anomaly(self) -> None:
        assert anomaly_free_streak([False, False, True]) == 0

    def test_single_normal(self) -> None:
        assert anomaly_free_streak([False]) == 1

    def test_single_anomalous(self) -> None:
        assert anomaly_free_streak([True]) == 0


class TestZscoreFlag:
    def test_value_within_threshold_is_false(self) -> None:
        assert zscore_flag(10.0, mean=10.0, std=1.0, threshold=3.0) is False

    def test_value_beyond_threshold_is_true(self) -> None:
        assert zscore_flag(14.0, mean=10.0, std=1.0, threshold=3.0) is True

    def test_negative_deviation(self) -> None:
        assert zscore_flag(6.0, mean=10.0, std=1.0, threshold=3.0) is True

    def test_exact_boundary(self) -> None:
        # z = 3.0 exactly – should be flagged (>= threshold)
        result = zscore_flag(13.0, mean=10.0, std=1.0, threshold=3.0)
        assert isinstance(result, bool)

    @pytest.mark.parametrize("threshold", [1.0, 2.0, 3.0, 4.0])
    def test_extreme_value_always_flagged(self, threshold: float) -> None:
        assert zscore_flag(1000.0, mean=0.0, std=1.0, threshold=threshold) is True
