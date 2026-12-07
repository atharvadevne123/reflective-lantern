"""Third extended batch of tests for temporal-pulse anomaly utilities."""

from __future__ import annotations

import numpy as np
import pytest

from app.anomaly import (
    anomaly_burst_count,
    anomaly_density,
    anomaly_score_summary,
    consecutive_anomaly_lengths,
    flag_recurring_anomalies,
    normalise_scores,
    score_percentile_threshold,
)


class TestAnomalyScoreSummary:
    def test_empty_returns_zeros(self):
        result = anomaly_score_summary([])
        assert result == {"mean": 0.0, "max": 0.0, "min": 0.0, "p90": 0.0}

    def test_single_score(self):
        result = anomaly_score_summary([5.0])
        assert result["mean"] == pytest.approx(5.0)
        assert result["max"] == pytest.approx(5.0)
        assert result["min"] == pytest.approx(5.0)

    def test_mean_calculation(self):
        result = anomaly_score_summary([1.0, 2.0, 3.0])
        assert result["mean"] == pytest.approx(2.0)

    def test_max_min(self):
        result = anomaly_score_summary([1.0, 5.0, 3.0])
        assert result["max"] == pytest.approx(5.0)
        assert result["min"] == pytest.approx(1.0)

    def test_p90_monotone(self):
        scores = list(range(1, 101))
        result = anomaly_score_summary([float(s) for s in scores])
        assert result["p90"] == pytest.approx(np.percentile(scores, 90))

    def test_has_all_keys(self):
        result = anomaly_score_summary([1.0, 2.0])
        assert set(result.keys()) == {"mean", "max", "min", "p90"}


class TestNormaliseScores:
    def test_empty_returns_empty(self):
        assert normalise_scores([]) == []

    def test_min_max_range(self):
        result = normalise_scores([1.0, 3.0, 5.0])
        assert min(result) == pytest.approx(0.0)
        assert max(result) == pytest.approx(1.0)

    def test_all_same_returns_zeros(self):
        result = normalise_scores([3.0, 3.0, 3.0])
        assert result == [0.0, 0.0, 0.0]

    def test_length_preserved(self):
        scores = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert len(normalise_scores(scores)) == len(scores)

    def test_single_value_zero(self):
        result = normalise_scores([7.0])
        assert result == [0.0]

    @pytest.mark.parametrize(
        "scores",
        [
            [0.0, 1.0, 2.0],
            [100.0, 200.0, 300.0],
            [-1.0, 0.0, 1.0],
        ],
    )
    def test_normalised_in_0_1(self, scores):
        result = normalise_scores(scores)
        assert all(0.0 <= v <= 1.0 for v in result)


class TestFlagRecurringAnomalies:
    def test_empty_labels(self):
        assert flag_recurring_anomalies([]) == []

    def test_single_occurrence_excluded(self):
        result = flag_recurring_anomalies(["disk_full", "cpu_spike"])
        assert result == []

    def test_recurring_included(self):
        result = flag_recurring_anomalies(["disk_full", "disk_full", "cpu_spike"])
        assert "disk_full" in result

    def test_sorted_output(self):
        result = flag_recurring_anomalies(["z_error", "z_error", "a_error", "a_error"])
        assert result == sorted(result)

    def test_custom_min_occurrences(self):
        result = flag_recurring_anomalies(["x", "x", "x", "y", "y"], min_occurrences=3)
        assert "x" in result
        assert "y" not in result


class TestAnomalyBurstCount:
    def test_no_scores(self):
        assert anomaly_burst_count([], threshold=1.0) == 0

    def test_no_anomalies(self):
        result = anomaly_burst_count([0.1, 0.2, 0.3], threshold=1.0)
        assert result == 0

    def test_single_burst(self):
        scores = [0.0, 2.0, 2.0, 2.0, 0.0]
        result = anomaly_burst_count(scores, threshold=1.0, min_burst=3)
        assert result == 1

    def test_burst_too_short_not_counted(self):
        scores = [2.0, 2.0, 0.0]
        result = anomaly_burst_count(scores, threshold=1.0, min_burst=3)
        assert result == 0

    def test_two_bursts(self):
        scores = [2.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0]
        result = anomaly_burst_count(scores, threshold=1.0, min_burst=3)
        assert result == 2


class TestScorePercentileThreshold:
    def test_empty_returns_zero(self):
        assert score_percentile_threshold([]) == 0.0

    def test_p50_is_median(self):
        scores = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = score_percentile_threshold(scores, 50.0)
        assert result == pytest.approx(np.percentile(scores, 50))

    def test_p100_is_max(self):
        scores = [1.0, 2.0, 5.0]
        result = score_percentile_threshold(scores, 100.0)
        assert result == pytest.approx(5.0)

    def test_returns_float(self):
        result = score_percentile_threshold([1.0, 2.0])
        assert isinstance(result, float)


class TestConsecutiveAnomalyLengths:
    def test_no_anomalies(self):
        assert consecutive_anomaly_lengths([False, False]) == []

    def test_single_run(self):
        result = consecutive_anomaly_lengths([False, True, True, True, False])
        assert result == [3]

    def test_multiple_runs(self):
        result = consecutive_anomaly_lengths([True, True, False, True])
        assert result == [2, 1]

    def test_all_anomalies(self):
        result = consecutive_anomaly_lengths([True, True, True])
        assert result == [3]

    def test_empty_flags(self):
        assert consecutive_anomaly_lengths([]) == []


class TestAnomalyDensity:
    def test_empty_returns_empty(self):
        assert anomaly_density([], 1.0) == []

    def test_no_anomalies_zero_density(self):
        result = anomaly_density([0.1, 0.2, 0.3], 1.0)
        assert all(d == 0.0 for d in result)

    def test_all_anomalies_full_density(self):
        result = anomaly_density([2.0, 2.0, 2.0], 1.0, window=3)
        assert result[-1] == pytest.approx(1.0)

    def test_length_preserved(self):
        scores = [1.0, 2.0, 0.5, 3.0, 1.5]
        result = anomaly_density(scores, 1.0)
        assert len(result) == len(scores)
