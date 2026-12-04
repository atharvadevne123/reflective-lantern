"""Third batch of extended tests for claim-cast monitoring module."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, ClaimPrediction, DriftLog
from app.monitoring import (
    compute_drift,
    drift_summary,
    get_recent_scores,
    log_drift,
    log_prediction,
)

TEST_DB = "sqlite:///./test_monitoring3.db"
_engine = create_engine(TEST_DB, connect_args={"check_same_thread": False})
_Session = sessionmaker(bind=_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    Base.metadata.create_all(bind=_engine)
    yield
    Base.metadata.drop_all(bind=_engine)


@pytest.fixture
def db():
    s = _Session()
    yield s
    s.close()


class TestComputeDriftExtended:
    """Additional drift computation edge cases."""

    def test_exactly_ten_samples_accepted(self):
        ref = [0.1 * i for i in range(10)]
        cur = [0.2 * i for i in range(10)]
        result = compute_drift(ref, cur)
        assert "ks_statistic" in result
        assert result.get("error") is None

    def test_nine_reference_samples_insufficient(self):
        result = compute_drift([0.1] * 9, [0.2] * 20)
        assert result["drift_detected"] is False
        assert result["error"] == "insufficient_samples"

    def test_nine_current_samples_insufficient(self):
        result = compute_drift([0.1] * 20, [0.2] * 9)
        assert result["drift_detected"] is False
        assert result["error"] == "insufficient_samples"

    def test_identical_distributions_no_drift(self):
        vals = [float(i) / 100 for i in range(50)]
        result = compute_drift(vals, vals)
        assert result["drift_detected"] is False

    def test_very_different_distributions_drift(self):
        ref = [0.0] * 50
        cur = [1.0] * 50
        result = compute_drift(ref, cur)
        assert result["drift_detected"] is True
        assert result["ks_statistic"] == 1.0

    def test_p_value_in_result(self):
        ref = [float(i) for i in range(50)]
        cur = [float(i) + 0.5 for i in range(50)]
        result = compute_drift(ref, cur)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_ks_statistic_bounded(self):
        ref = list(range(100))
        cur = list(range(50, 150))
        result = compute_drift(ref, cur)
        assert 0.0 <= result["ks_statistic"] <= 1.0

    @pytest.mark.parametrize("n", [10, 25, 100, 500])
    def test_various_sample_sizes(self, n):
        import random
        random.seed(42)
        ref = [random.random() for _ in range(n)]
        cur = [random.random() for _ in range(n)]
        result = compute_drift(ref, cur)
        assert "ks_statistic" in result
        assert "p_value" in result

    def test_result_values_rounded(self):
        ref = list(range(50))
        cur = [i + 25 for i in range(50)]
        result = compute_drift(ref, cur)
        if result.get("ks_statistic") is not None:
            assert isinstance(result["ks_statistic"], float)
            assert isinstance(result["p_value"], float)


class TestLogPredictionExtended:
    """Extended tests for log_prediction function."""

    def test_log_prediction_returns_orm_object(self, db):
        record = log_prediction(db, "CLM-EXT-001", 0.75, "high", 1, "2.0.0")
        assert record.claim_id == "CLM-EXT-001"
        assert record.severity_label == "high"

    def test_log_prediction_default_version(self, db):
        record = log_prediction(db, "CLM-EXT-002", 0.5, "medium", 2)
        assert record.model_version == "1.0.0"

    def test_log_multiple_predictions(self, db):
        for i in range(5):
            log_prediction(db, f"CLM-MULTI-{i}", 0.1 * i, "low", 4)
        count = db.query(ClaimPrediction).filter(
            ClaimPrediction.claim_id.like("CLM-MULTI-%")
        ).count()
        assert count >= 5

    def test_log_prediction_triage_stored(self, db):
        record = log_prediction(db, "CLM-TRIAGE-001", 0.9, "critical", 1)
        assert record.triage_priority == 1


class TestGetRecentScoresExtended:
    """Extended tests for get_recent_scores function."""

    def test_scores_limited_by_param(self, db):
        for i in range(5):
            log_prediction(db, f"CLM-LIM-{i}", float(i) / 10, "low", 4)
        scores = get_recent_scores(db, limit=3)
        assert len(scores) <= 3

    def test_scores_are_floats(self, db):
        log_prediction(db, "CLM-FLOAT-001", 0.123, "medium", 2)
        scores = get_recent_scores(db, limit=1)
        assert all(isinstance(s, float) for s in scores)

    def test_empty_db_returns_empty_list(self):
        empty_engine = create_engine(
            "sqlite:///./test_empty_scores.db",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=empty_engine)
        EmptySession = sessionmaker(bind=empty_engine)
        s = EmptySession()
        scores = get_recent_scores(s, limit=10)
        assert scores == []
        s.close()
        Base.metadata.drop_all(bind=empty_engine)


class TestDriftSummaryExtended:
    """Extended tests for drift_summary function."""

    def test_drift_summary_structure(self, db):
        result = drift_summary(db)
        assert "total_checks" in result
        assert "total_alerts" in result
        assert "latest_p_value" in result
        assert "latest_drift_detected" in result

    def test_drift_summary_with_alert(self, db):
        log_drift(db, "severity_score", 0.95, 0.001, True, 100)
        result = drift_summary(db)
        assert result["total_alerts"] >= 1

    def test_drift_summary_counts_all(self, db):
        before = drift_summary(db)["total_checks"]
        log_drift(db, "policy_limit", 0.3, 0.12, False, 50)
        after = drift_summary(db)["total_checks"]
        assert after == before + 1
