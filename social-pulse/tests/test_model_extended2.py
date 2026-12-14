"""Extended tests for model helpers: format_train_summary and model_metrics_summary."""

from __future__ import annotations

import pytest

from app.model import (
    TrainResult,
    format_train_summary,
    generate_synthetic_data,
    model_metrics_summary,
)


def _make_train_result(**kwargs) -> TrainResult:
    defaults = dict(
        run_id="run-123",
        model_version="1.0.0",
        auc_roc=0.88,
        f1=0.75,
        precision=0.80,
        recall=0.70,
        train_samples=500,
        feature_names=["f1", "f2"],
        cv_auc_scores=[0.85, 0.87, 0.86],
    )
    defaults.update(kwargs)
    return TrainResult(**defaults)


def test_format_train_summary_contains_run_id() -> None:
    result = _make_train_result()
    summary = format_train_summary(result)
    assert "run-123" in summary


def test_format_train_summary_contains_auc() -> None:
    result = _make_train_result(auc_roc=0.9123)
    summary = format_train_summary(result)
    assert "0.9123" in summary


def test_format_train_summary_contains_samples() -> None:
    result = _make_train_result(train_samples=1234)
    summary = format_train_summary(result)
    assert "1234" in summary


def test_model_metrics_summary_has_expected_keys() -> None:
    result = _make_train_result()
    summary = model_metrics_summary(result)
    for key in ("auc_roc", "f1", "precision", "recall"):
        assert key in summary


def test_model_metrics_summary_values_match() -> None:
    result = _make_train_result(auc_roc=0.91, f1=0.82)
    summary = model_metrics_summary(result)
    assert summary["auc_roc"] == pytest.approx(0.91)
    assert summary["f1"] == pytest.approx(0.82)


def test_generate_synthetic_data_length() -> None:
    samples, labels = generate_synthetic_data(n=50)
    assert len(samples) == 50
    assert len(labels) == 50


def test_generate_synthetic_data_has_text_field() -> None:
    samples, _ = generate_synthetic_data(n=10)
    assert all("text" in s for s in samples)


def test_generate_synthetic_data_binary_labels() -> None:
    _, labels = generate_synthetic_data(n=100)
    assert set(labels).issubset({0, 1})


def test_train_result_dataclass_fields() -> None:
    result = _make_train_result()
    assert result.run_id == "run-123"
    assert result.model_version == "1.0.0"
    assert result.train_samples == 500
