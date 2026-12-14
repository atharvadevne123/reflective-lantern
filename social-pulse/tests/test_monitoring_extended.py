"""Extended tests for social-pulse monitoring module."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def test_drift_threshold_constant():
    """DRIFT_THRESHOLD is set to expected default."""
    from app.monitoring import DRIFT_THRESHOLD

    assert DRIFT_THRESHOLD == 0.05


def test_min_sample_size_constant():
    """MIN_SAMPLE_SIZE is set to expected default."""
    from app.monitoring import MIN_SAMPLE_SIZE

    assert MIN_SAMPLE_SIZE == 50


def test_get_drift_summary_empty_db():
    """get_drift_summary returns empty list when no drift records exist."""
    from app.monitoring import get_drift_summary

    db = MagicMock()
    mock_query = MagicMock()
    db.query.return_value = mock_query
    mock_query.order_by.return_value = mock_query
    mock_query.limit.return_value = mock_query
    mock_query.all.return_value = []
    result = get_drift_summary(db, limit=10)
    assert result == []


def test_get_drift_summary_formats_records():
    """get_drift_summary converts DriftRecord ORM rows to dicts."""
    from app.monitoring import get_drift_summary

    db = MagicMock()
    mock_record = MagicMock()
    mock_record.feature_name = "viral_probability"
    mock_record.ks_statistic = 0.15
    mock_record.p_value = 0.03
    mock_record.drift_detected = True
    mock_record.sample_size = 100
    mock_record.checked_at = datetime(2026, 1, 1, 12, 0, 0)
    mock_query = MagicMock()
    db.query.return_value = mock_query
    mock_query.order_by.return_value = mock_query
    mock_query.limit.return_value = mock_query
    mock_query.all.return_value = [mock_record]
    result = get_drift_summary(db, limit=5)
    assert len(result) == 1
    assert result[0]["feature_name"] == "viral_probability"
    assert result[0]["drift_detected"] is True
    assert result[0]["p_value"] == 0.03


def test_should_retrain_false_below_threshold():
    """should_retrain returns False when count is below min_new_samples."""
    from app.monitoring import should_retrain

    db = MagicMock()
    db.query.return_value.count.return_value = 500
    assert should_retrain(db, min_new_samples=1000) is False


def test_should_retrain_true_at_threshold():
    """should_retrain returns True when count meets min_new_samples."""
    from app.monitoring import should_retrain

    db = MagicMock()
    db.query.return_value.count.return_value = 1000
    assert should_retrain(db, min_new_samples=1000) is True


def test_get_feature_distribution_unknown_feature():
    """get_feature_distribution returns empty dict for unknown feature name."""
    from app.monitoring import get_feature_distribution

    db = MagicMock()
    result = get_feature_distribution(db, feature="nonexistent_field_xyz")
    assert result == {}


def test_get_feature_distribution_no_rows():
    """get_feature_distribution returns empty dict when no predictions exist."""
    from app.monitoring import get_feature_distribution

    db = MagicMock()
    db.query.return_value.all.return_value = []
    result = get_feature_distribution(db, feature="viral_probability")
    assert result == {}


def test_get_prediction_percentiles_unknown_feature():
    """get_prediction_percentiles returns empty dict for unknown feature."""
    from app.monitoring import get_prediction_percentiles

    db = MagicMock()
    result = get_prediction_percentiles(db, feature="nonexistent_xyz")
    assert result == {}


def test_run_drift_check_skips_on_small_sample():
    """run_drift_check skips and returns [] when samples are insufficient."""
    from app.monitoring import run_drift_check

    db = MagicMock()
    mock_query = MagicMock()
    db.query.return_value = mock_query
    mock_query.filter.return_value = mock_query
    mock_query.all.return_value = []  # zero rows for both windows
    result = run_drift_check(db, reference_window_days=30, current_window_days=7)
    assert result == []
