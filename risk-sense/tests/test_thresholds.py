"""Threshold optimisation tests for Risk-Sense."""

from __future__ import annotations

import numpy as np
import pytest

from app.thresholds import _metric_score, find_optimal_threshold


def test_find_optimal_threshold_returns_float():
    y_true = [0, 1, 0, 1, 1, 0, 1, 0]
    y_scores = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.85, 0.15]
    result = find_optimal_threshold(y_true, y_scores, metric="f1")
    assert isinstance(result, float)


def test_find_optimal_threshold_in_valid_range():
    y_true = [0, 1, 0, 1, 1, 0, 1, 0]
    y_scores = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.85, 0.15]
    result = find_optimal_threshold(y_true, y_scores, metric="f1")
    assert 0.0 <= result <= 1.0


def test_find_optimal_threshold_separable_data():
    y_true = [0] * 50 + [1] * 50
    y_scores = [0.1] * 50 + [0.9] * 50
    result = find_optimal_threshold(y_true, y_scores, metric="f1")
    assert 0.1 < result < 0.9


def test_metric_score_perfect_f1():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0])
    score = _metric_score(y_true, y_pred, "f1")
    assert score == pytest.approx(1.0)


def test_metric_score_zero_f1():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0, 0, 1, 1])
    score = _metric_score(y_true, y_pred, "f1")
    assert score == pytest.approx(0.0)


def test_metric_score_perfect_accuracy():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    score = _metric_score(y_true, y_pred, "accuracy")
    assert score == pytest.approx(1.0)


def test_metric_score_perfect_precision():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    score = _metric_score(y_true, y_pred, "precision")
    assert score == pytest.approx(1.0)


def test_metric_score_perfect_recall():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0])
    score = _metric_score(y_true, y_pred, "recall")
    assert score == pytest.approx(1.0)


def test_metric_score_unsupported_metric_raises():
    y_true = np.array([1, 0])
    y_pred = np.array([1, 0])
    with pytest.raises(ValueError):
        _metric_score(y_true, y_pred, "unknown_metric")


@pytest.mark.parametrize(
    "metric",
    ["f1", "precision", "recall", "accuracy"],
)
def test_metric_score_returns_value_in_range(metric):
    y_true = np.array([1, 0, 1, 0, 1])
    y_pred = np.array([1, 0, 0, 0, 1])
    score = _metric_score(y_true, y_pred, metric)
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize(
    "metric",
    ["f1", "precision", "recall", "accuracy"],
)
def test_find_optimal_threshold_various_metrics(metric):
    y_true = [0, 1, 0, 1, 1, 0, 1, 0] * 5
    y_scores = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.85, 0.15] * 5
    result = find_optimal_threshold(y_true, y_scores, metric=metric)
    assert 0.0 <= result <= 1.0
