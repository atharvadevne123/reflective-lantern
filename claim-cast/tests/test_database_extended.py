"""Extended tests for claim-cast database models and session management."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, ClaimPrediction, DriftLog, get_db

TEST_DB = "sqlite:///./test_database_ext.db"
_engine = create_engine(TEST_DB, connect_args={"check_same_thread": False})
_Session = sessionmaker(bind=_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_tables():
    Base.metadata.create_all(bind=_engine)
    yield
    Base.metadata.drop_all(bind=_engine)


@pytest.fixture
def db():
    s = _Session()
    yield s
    s.close()


class TestClaimPredictionModel:
    """Tests for ClaimPrediction ORM model."""

    def test_create_prediction_record(self, db):
        record = ClaimPrediction(
            claim_id="CLM-DB-001",
            severity_score=0.85,
            severity_label="high",
            triage_priority=1,
            model_version="1.0.0",
            created_at=datetime.now(UTC),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.id is not None
        assert record.claim_id == "CLM-DB-001"

    def test_prediction_default_model_version(self, db):
        record = ClaimPrediction(
            claim_id="CLM-DB-002",
            severity_score=0.5,
            severity_label="medium",
            triage_priority=2,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.model_version == "1.0.0"

    def test_prediction_created_at_default(self, db):
        record = ClaimPrediction(
            claim_id="CLM-DB-003",
            severity_score=0.3,
            severity_label="low",
            triage_priority=4,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.created_at is not None

    def test_query_by_claim_id(self, db):
        db.add(
            ClaimPrediction(
                claim_id="CLM-QUERY-001",
                severity_score=0.7,
                severity_label="high",
                triage_priority=1,
            )
        )
        db.commit()
        result = db.query(ClaimPrediction).filter_by(claim_id="CLM-QUERY-001").first()
        assert result is not None
        assert result.severity_label == "high"

    def test_multiple_predictions_same_claim(self, db):
        for i in range(3):
            db.add(
                ClaimPrediction(
                    claim_id="CLM-MULTI-QUERY",
                    severity_score=0.1 * (i + 1),
                    severity_label="low",
                    triage_priority=4,
                )
            )
        db.commit()
        count = db.query(ClaimPrediction).filter_by(claim_id="CLM-MULTI-QUERY").count()
        assert count >= 3

    def test_severity_score_float(self, db):
        record = ClaimPrediction(
            claim_id="CLM-FLOAT-TEST",
            severity_score=0.123456,
            severity_label="medium",
            triage_priority=2,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert isinstance(record.severity_score, float)

    @pytest.mark.parametrize(
        "label,priority",
        [
            ("low", 4),
            ("medium", 3),
            ("high", 2),
            ("critical", 1),
        ],
    )
    def test_all_severity_labels(self, db, label, priority):
        record = ClaimPrediction(
            claim_id=f"CLM-SEV-{label}",
            severity_score=0.5,
            severity_label=label,
            triage_priority=priority,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.severity_label == label
        assert record.triage_priority == priority


class TestDriftLogModel:
    """Tests for DriftLog ORM model."""

    def test_create_drift_log(self, db):
        record = DriftLog(
            feature_name="severity_score",
            ks_statistic=0.35,
            p_value=0.02,
            drift_detected=1,
            sample_size=200,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.id is not None
        assert record.feature_name == "severity_score"

    def test_drift_log_no_drift(self, db):
        record = DriftLog(
            feature_name="policy_limit",
            ks_statistic=0.05,
            p_value=0.72,
            drift_detected=0,
            sample_size=150,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.drift_detected == 0

    def test_drift_log_created_at(self, db):
        record = DriftLog(
            feature_name="claim_age_days",
            ks_statistic=0.1,
            p_value=0.5,
            drift_detected=0,
            sample_size=100,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert record.created_at is not None

    def test_query_drifted_features(self, db):
        db.add(
            DriftLog(
                feature_name="geo_risk_tier",
                ks_statistic=0.9,
                p_value=0.001,
                drift_detected=1,
                sample_size=200,
            )
        )
        db.commit()
        drifted = db.query(DriftLog).filter(DriftLog.drift_detected == 1).all()
        assert len(drifted) >= 1
        assert all(r.drift_detected == 1 for r in drifted)

    def test_count_drift_logs(self, db):
        before = db.query(DriftLog).count()
        db.add(
            DriftLog(
                feature_name="new_feature",
                ks_statistic=0.2,
                p_value=0.3,
                drift_detected=0,
                sample_size=50,
            )
        )
        db.commit()
        after = db.query(DriftLog).count()
        assert after == before + 1


class TestGetDbDependency:
    """Tests for the get_db FastAPI dependency."""

    def test_get_db_yields_session(self):
        gen = get_db()
        session = next(gen)
        assert session is not None
        try:
            next(gen)
        except StopIteration:
            pass
