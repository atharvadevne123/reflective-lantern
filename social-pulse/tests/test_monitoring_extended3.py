"""Extended tests for social-pulse monitoring module — prediction percentiles and drift count."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.monitoring import get_prediction_percentiles, recent_drift_count


class TestGetPredictionPercentiles:
    """Tests for get_prediction_percentiles."""

    def test_returns_default_percentile_keys(self) -> None:
        """Should return keys p25, p50, p75, p90, p99 by default."""
        db = MagicMock()
        db.query.return_value.all.return_value = [(v,) for v in np.linspace(0, 1, 200)]
        result = get_prediction_percentiles(db, "viral_probability")
        assert set(result.keys()) == {"p25", "p50", "p75", "p90", "p99"}

    def test_returns_empty_dict_for_unknown_feature(self) -> None:
        """Should return empty dict for a feature not on the ORM model."""
        db = MagicMock()
        result = get_prediction_percentiles(db, "nonexistent_feature_xyz")
        assert result == {}

    def test_returns_empty_dict_when_no_rows(self) -> None:
        """Should return empty dict when query yields no rows."""
        db = MagicMock()
        db.query.return_value.all.return_value = []
        result = get_prediction_percentiles(db, "viral_probability")
        assert result == {}

    def test_custom_percentiles(self) -> None:
        """Should use caller-supplied percentile list."""
        db = MagicMock()
        db.query.return_value.all.return_value = [(float(i),) for i in range(101)]
        result = get_prediction_percentiles(db, "viral_probability", percentiles=[0.1, 0.9])
        assert "p10" in result
        assert "p90" in result
        assert len(result) == 2

    def test_values_are_rounded_floats(self) -> None:
        """Percentile values should be floats rounded to 4 decimal places."""
        db = MagicMock()
        db.query.return_value.all.return_value = [(float(i) / 3,) for i in range(1, 101)]
        result = get_prediction_percentiles(db, "viral_probability")
        for v in result.values():
            assert isinstance(v, float)
            assert v == round(v, 4)

    def test_ignores_none_values(self) -> None:
        """None entries in query result should be excluded from computation."""
        db = MagicMock()
        db.query.return_value.all.return_value = [(None,), (0.5,), (1.0,), (None,)]
        result = get_prediction_percentiles(db, "viral_probability")
        assert result  # should still compute from non-None values

    @pytest.mark.parametrize("feature", ["viral_probability", "ensemble_confidence", "latency_ms"])
    def test_known_numeric_fields(self, feature: str) -> None:
        """Known numeric Prediction fields should return a non-empty dict."""
        db = MagicMock()
        db.query.return_value.all.return_value = [(float(i),) for i in range(1, 100)]
        result = get_prediction_percentiles(db, feature)
        assert result != {}


class TestRecentDriftCount:
    """Tests for recent_drift_count."""

    def test_returns_zero_when_no_records(self) -> None:
        """Should return 0 when no drift records exist."""
        db = MagicMock()
        db.query.return_value.order_by.return_value.limit.return_value.all.return_value = []
        assert recent_drift_count(db) == 0

    def test_counts_only_detected_drift(self) -> None:
        """Should count only records where drift_detected is True."""
        db = MagicMock()
        records = [
            MagicMock(drift_detected=True),
            MagicMock(drift_detected=False),
            MagicMock(drift_detected=True),
        ]
        db.query.return_value.order_by.return_value.limit.return_value.all.return_value = records
        assert recent_drift_count(db) == 2

    def test_default_limit_is_100(self) -> None:
        """Should pass limit=100 to the query by default."""
        db = MagicMock()
        q = db.query.return_value.order_by.return_value.limit
        q.return_value.all.return_value = []
        recent_drift_count(db)
        q.assert_called_once_with(100)

    def test_custom_limit(self) -> None:
        """Should pass caller-supplied limit to the query."""
        db = MagicMock()
        q = db.query.return_value.order_by.return_value.limit
        q.return_value.all.return_value = []
        recent_drift_count(db, limit=25)
        q.assert_called_once_with(25)

    def test_all_drifted(self) -> None:
        """Should return full count when all records indicate drift."""
        db = MagicMock()
        records = [MagicMock(drift_detected=True) for _ in range(10)]
        db.query.return_value.order_by.return_value.limit.return_value.all.return_value = records
        assert recent_drift_count(db) == 10
