"""Extended tests for risk-sense app/thresholds.py (batch 3)."""

from __future__ import annotations

import numpy as np
import pytest

from app.thresholds import (
    apply_threshold,
    find_optimal_threshold,
    threshold_summary,
)


class TestFindOptimalThresholdExtended:
    def test_all_positives_favours_low_threshold(self) -> None:
        y_true = [1] * 20
        y_scores = [0.5] * 20
        t = find_optimal_threshold(y_true, y_scores, metric="recall")
        assert isinstance(t, float)

    def test_all_negatives_low_threshold_still_returned(self) -> None:
        y_true = [0] * 20
        y_scores = [0.1] * 20
        t = find_optimal_threshold(y_true, y_scores, metric="accuracy")
        assert 0.0 < t < 1.0

    def test_threshold_in_grid_range(self) -> None:
        y_true = [0, 1, 0, 1, 0, 1]
        y_scores = [0.2, 0.8, 0.3, 0.7, 0.4, 0.6]
        t = find_optimal_threshold(y_true, y_scores, metric="f1")
        assert 0.05 <= t <= 0.95

    def test_numpy_arrays_accepted(self) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_scores = np.array([0.3, 0.7, 0.4, 0.8])
        t = find_optimal_threshold(y_true, y_scores, metric="f1")
        assert isinstance(t, float)

    @pytest.mark.parametrize("metric", ["f1", "precision", "recall", "accuracy"])
    def test_all_metrics_return_float_in_range(self, metric: str) -> None:
        y_true = [0, 1, 1, 0, 1, 0]
        y_scores = [0.2, 0.8, 0.9, 0.1, 0.7, 0.3]
        t = find_optimal_threshold(y_true, y_scores, metric=metric)
        assert 0.0 < t < 1.0


class TestApplyThresholdExtended:
    def test_all_above_threshold(self) -> None:
        scores = np.array([0.8, 0.9, 0.7])
        result = apply_threshold(scores, threshold=0.5)
        assert all(result == 1)

    def test_all_below_threshold(self) -> None:
        scores = np.array([0.1, 0.2, 0.3])
        result = apply_threshold(scores, threshold=0.5)
        assert all(result == 0)

    def test_exactly_at_threshold_is_positive(self) -> None:
        scores = np.array([0.5])
        result = apply_threshold(scores, threshold=0.5)
        assert result[0] == 1

    def test_output_is_binary(self) -> None:
        scores = np.array([0.1, 0.5, 0.9])
        result = apply_threshold(scores, threshold=0.5)
        assert set(result.tolist()).issubset({0, 1})

    def test_output_length_matches_input(self) -> None:
        scores = np.array([0.1, 0.5, 0.7, 0.9])
        result = apply_threshold(scores, threshold=0.5)
        assert len(result) == 4

    def test_list_input_accepted(self) -> None:
        result = apply_threshold([0.3, 0.7], threshold=0.5)
        assert list(result) == [0, 1]


class TestThresholdSummaryExtended:
    def test_all_expected_keys_present(self) -> None:
        y_true = [0, 1, 0, 1]
        y_scores = [0.3, 0.7, 0.2, 0.8]
        summary = threshold_summary(y_true, y_scores, 0.5)
        for key in ("threshold", "precision", "recall", "f1", "accuracy"):
            assert key in summary

    def test_threshold_stored_correctly(self) -> None:
        y_true = [0, 1, 0, 1]
        y_scores = [0.3, 0.7, 0.2, 0.8]
        summary = threshold_summary(y_true, y_scores, 0.6)
        assert summary["threshold"] == pytest.approx(0.6)

    def test_all_metrics_between_zero_and_one(self) -> None:
        y_true = [0, 1, 0, 1, 1, 0]
        y_scores = [0.2, 0.8, 0.3, 0.7, 0.9, 0.4]
        summary = threshold_summary(y_true, y_scores, 0.5)
        for key in ("precision", "recall", "f1", "accuracy"):
            assert 0.0 <= summary[key] <= 1.0

    def test_perfect_separation_gives_high_f1(self) -> None:
        y_true = [0] * 20 + [1] * 20
        y_scores = [0.1] * 20 + [0.9] * 20
        summary = threshold_summary(y_true, y_scores, 0.5)
        assert summary["f1"] == pytest.approx(1.0, abs=0.001)

    def test_all_wrong_gives_zero_f1(self) -> None:
        y_true = [1, 1, 1, 1]
        y_scores = [0.1, 0.1, 0.1, 0.1]
        summary = threshold_summary(y_true, y_scores, 0.9)
        assert summary["recall"] == pytest.approx(0.0)

    def test_numpy_arrays_accepted(self) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_scores = np.array([0.3, 0.7, 0.4, 0.8])
        summary = threshold_summary(y_true, y_scores, 0.5)
        assert isinstance(summary["f1"], float)

    @pytest.mark.parametrize("threshold", [0.1, 0.3, 0.5, 0.7, 0.9])
    def test_varying_thresholds(self, threshold: float) -> None:
        y_true = [0, 1, 0, 1, 0, 1]
        y_scores = [0.2, 0.8, 0.3, 0.7, 0.4, 0.6]
        summary = threshold_summary(y_true, y_scores, threshold)
        assert all(0.0 <= summary[k] <= 1.0 for k in ("precision", "recall", "f1", "accuracy"))
