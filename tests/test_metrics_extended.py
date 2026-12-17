"""Extended tests for metrics module."""

from __future__ import annotations

import pytest

from app.metrics import (
    classification_metrics,
    mae,
    mape,
    r_squared,
    rmse,
)


def test_mae_perfect_prediction() -> None:
    assert mae([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_mae_basic() -> None:
    result = mae([1.0, 3.0], [2.0, 2.0])
    assert result == pytest.approx(1.0)


def test_mae_empty() -> None:
    with pytest.raises((ValueError, ZeroDivisionError)):
        mae([], [])


def test_rmse_perfect() -> None:
    assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_rmse_basic() -> None:
    result = rmse([0.0, 0.0], [1.0, 1.0])
    assert result == pytest.approx(1.0)


def test_r_squared_perfect() -> None:
    result = r_squared([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert result == pytest.approx(1.0)


def test_r_squared_no_signal() -> None:
    result = r_squared([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert result == pytest.approx(0.0)


def test_mape_basic() -> None:
    result = mape([10.0, 20.0], [11.0, 22.0])
    assert result > 0.0


def test_mape_perfect() -> None:
    result = mape([10.0, 20.0], [10.0, 20.0])
    assert result == 0.0


def test_classification_metrics_all_correct() -> None:
    result = classification_metrics([1, 0, 1, 0], [1, 0, 1, 0])
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)


def test_classification_metrics_all_wrong() -> None:
    result = classification_metrics([1, 1, 1], [0, 0, 0])
    assert result["recall"] == pytest.approx(0.0)


def test_classification_metrics_custom_label() -> None:
    result = classification_metrics([2, 2, 1], [2, 1, 2], positive_label=2)
    assert "precision" in result
    assert "recall" in result
    assert "f1" in result
