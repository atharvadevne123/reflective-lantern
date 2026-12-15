"""Extended threshold optimisation tests for Risk-Sense — batch 5."""

from __future__ import annotations

import numpy as np
import pytest

from app.thresholds import (
    apply_threshold,
    find_optimal_threshold,
    threshold_summary,
)


def test_find_optimal_threshold_all_positives():
    y_true = np.ones(50, dtype=int)
    y_scores = np.linspace(0.1, 1.0, 50)
    threshold = find_optimal_threshold(y_true, y_scores, metric="recall")
    assert 0.0 < threshold <= 1.0


def test_find_optimal_threshold_f1_in_valid_range():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 100)
    y_scores = rng.uniform(0.0, 1.0, 100)
    threshold = find_optimal_threshold(y_true, y_scores, metric="f1")
    assert 0.05 <= threshold <= 0.95


def test_find_optimal_threshold_precision_metric():
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, 80)
    y_scores = rng.uniform(0.0, 1.0, 80)
    threshold = find_optimal_threshold(y_true, y_scores, metric="precision")
    assert 0.05 <= threshold <= 0.95


def test_apply_threshold_above_returns_one():
    scores = np.array([0.6, 0.7, 0.9])
    result = apply_threshold(scores, threshold=0.5)
    assert all(result == 1)


def test_apply_threshold_below_returns_zero():
    scores = np.array([0.1, 0.2, 0.4])
    result = apply_threshold(scores, threshold=0.5)
    assert all(result == 0)


def test_apply_threshold_at_boundary_returns_one():
    scores = np.array([0.5])
    result = apply_threshold(scores, threshold=0.5)
    assert result[0] == 1


def test_threshold_summary_contains_all_keys():
    y_true = np.array([1, 0, 1, 0, 1])
    y_scores = np.array([0.8, 0.3, 0.7, 0.2, 0.9])
    summary = threshold_summary(y_true, y_scores, threshold=0.5)
    for key in ["threshold", "precision", "recall", "f1", "accuracy"]:
        assert key in summary


def test_threshold_summary_perfect_classifier():
    y_true = np.array([1, 0, 1, 0])
    y_scores = np.array([0.9, 0.1, 0.8, 0.2])
    summary = threshold_summary(y_true, y_scores, threshold=0.5)
    assert summary["precision"] == pytest.approx(1.0, abs=1e-4)
    assert summary["recall"] == pytest.approx(1.0, abs=1e-4)
    assert summary["f1"] == pytest.approx(1.0, abs=1e-4)


def test_threshold_summary_all_metrics_in_01_range():
    y_true = np.array([1, 1, 0, 0, 1])
    y_scores = np.array([0.6, 0.4, 0.7, 0.3, 0.8])
    summary = threshold_summary(y_true, y_scores, threshold=0.5)
    for key in ["precision", "recall", "f1", "accuracy"]:
        assert 0.0 <= summary[key] <= 1.0


def test_metric_score_unsupported_metric_raises():
    from app.thresholds import _metric_score

    with pytest.raises(ValueError, match="Unknown metric"):
        _metric_score(np.array([1, 0]), np.array([1, 0]), metric="auc")


@pytest.mark.parametrize("metric", ["f1", "precision", "recall", "accuracy"])
def test_find_optimal_threshold_all_metrics_no_error(metric: str):
    rng = np.random.default_rng(99)
    y_true = rng.integers(0, 2, 60)
    y_scores = rng.uniform(0.0, 1.0, 60)
    threshold = find_optimal_threshold(y_true, y_scores, metric=metric)
    assert 0.0 < threshold < 1.0
