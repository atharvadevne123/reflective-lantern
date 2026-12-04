"""Extended tests for risk-sense threshold optimisation."""

from __future__ import annotations

import pytest
import numpy as np

from app.thresholds import (
    apply_threshold,
    find_optimal_threshold,
    threshold_summary,
)


class TestApplyThreshold:
    def test_above_threshold_gives_one(self):
        result = apply_threshold(np.array([0.8]), 0.5)
        assert result[0] == 1

    def test_below_threshold_gives_zero(self):
        result = apply_threshold(np.array([0.3]), 0.5)
        assert result[0] == 0

    def test_exactly_at_threshold_gives_one(self):
        result = apply_threshold(np.array([0.5]), 0.5)
        assert result[0] == 1

    def test_all_zeros_when_threshold_high(self):
        scores = np.array([0.1, 0.2, 0.3])
        result = apply_threshold(scores, 0.9)
        assert all(r == 0 for r in result)

    def test_all_ones_when_threshold_low(self):
        scores = np.array([0.8, 0.9, 1.0])
        result = apply_threshold(scores, 0.1)
        assert all(r == 1 for r in result)

    def test_returns_int_array(self):
        result = apply_threshold(np.array([0.6]), 0.5)
        assert result.dtype in (np.int32, np.int64, int)

    @pytest.mark.parametrize("threshold", [0.1, 0.3, 0.5, 0.7, 0.9])
    def test_various_thresholds(self, threshold):
        scores = np.linspace(0.0, 1.0, 11)
        result = apply_threshold(scores, threshold)
        assert set(result).issubset({0, 1})


class TestFindOptimalThreshold:
    def test_returns_float(self):
        y_true = [1, 0, 1, 0, 1]
        y_scores = [0.8, 0.2, 0.9, 0.1, 0.7]
        result = find_optimal_threshold(y_true, y_scores)
        assert isinstance(result, float)

    def test_in_range_0_1(self):
        y_true = [1, 0, 1, 0]
        y_scores = [0.8, 0.3, 0.9, 0.2]
        result = find_optimal_threshold(y_true, y_scores)
        assert 0.0 < result < 1.0

    def test_all_positive_clear_threshold(self):
        y_true = [0, 0, 1, 1]
        y_scores = [0.1, 0.2, 0.8, 0.9]
        result = find_optimal_threshold(y_true, y_scores, metric="f1")
        assert result > 0.3

    @pytest.mark.parametrize("metric", ["f1", "precision", "recall", "accuracy"])
    def test_supported_metrics(self, metric):
        y_true = [1, 0, 1, 0, 1]
        y_scores = [0.8, 0.2, 0.9, 0.1, 0.7]
        result = find_optimal_threshold(y_true, y_scores, metric=metric)
        assert 0.0 < result < 1.0


class TestThresholdSummary:
    def test_has_expected_keys(self):
        y_true = [1, 0, 1, 0]
        y_scores = [0.8, 0.2, 0.9, 0.1]
        result = threshold_summary(y_true, y_scores, 0.5)
        assert set(result.keys()) == {"threshold", "precision", "recall", "f1", "accuracy"}

    def test_threshold_stored(self):
        y_true = [1, 0]
        y_scores = [0.8, 0.2]
        result = threshold_summary(y_true, y_scores, 0.5)
        assert result["threshold"] == pytest.approx(0.5)

    def test_perfect_classifier(self):
        y_true = [1, 0, 1, 0]
        y_scores = [0.9, 0.1, 0.8, 0.2]
        result = threshold_summary(y_true, y_scores, 0.5)
        assert result["accuracy"] == pytest.approx(1.0)
        assert result["f1"] == pytest.approx(1.0)

    def test_all_metrics_in_0_1(self):
        y_true = [1, 0, 1, 0, 1]
        y_scores = [0.7, 0.3, 0.8, 0.4, 0.6]
        result = threshold_summary(y_true, y_scores, 0.5)
        for key in ("precision", "recall", "f1", "accuracy"):
            assert 0.0 <= result[key] <= 1.0

    def test_low_threshold_high_recall(self):
        y_true = [1, 1, 1, 0]
        y_scores = [0.4, 0.5, 0.6, 0.3]
        result = threshold_summary(y_true, y_scores, 0.1)
        assert result["recall"] == pytest.approx(1.0)

    def test_high_threshold_low_recall(self):
        y_true = [1, 1, 1, 0]
        y_scores = [0.4, 0.5, 0.6, 0.3]
        result = threshold_summary(y_true, y_scores, 0.95)
        assert result["recall"] == pytest.approx(0.0)
