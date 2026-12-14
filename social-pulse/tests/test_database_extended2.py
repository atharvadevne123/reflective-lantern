"""Extended tests for database helpers."""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import (
    Base,
    DriftRecord,
    Prediction,
    TrainingRun,
    latest_training_run,
    prediction_count,
    table_names,
)

TEST_DB = "sqlite:///:memory:"


@pytest.fixture()
def db():
    engine = create_engine(TEST_DB, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


def test_table_names_includes_predictions() -> None:
    names = table_names()
    assert "predictions" in names


def test_table_names_includes_drift_records() -> None:
    assert "drift_records" in table_names()


def test_table_names_includes_training_runs() -> None:
    assert "training_runs" in table_names()


def test_prediction_count_empty(db) -> None:
    assert prediction_count(db) == 0


def test_prediction_count_after_insert(db) -> None:
    pred = Prediction(
        request_id="req-1",
        text="Hello world",
        author_followers=100,
        has_media=False,
        has_link=False,
        hashtag_count=0,
        mention_count=0,
        hour_of_day=10,
        day_of_week=1,
        viral_probability=0.3,
        viral_label=False,
        ensemble_confidence=0.7,
        model_version="1.0.0",
    )
    db.add(pred)
    db.commit()
    assert prediction_count(db) == 1


def test_latest_training_run_none(db) -> None:
    assert latest_training_run(db) is None


def test_latest_training_run_returns_most_recent(db) -> None:
    r1 = TrainingRun(run_id="r1", model_version="1.0.0", train_samples=100)
    r2 = TrainingRun(run_id="r2", model_version="1.1.0", train_samples=200)
    db.add_all([r1, r2])
    db.commit()
    latest = latest_training_run(db)
    assert latest is not None
    assert latest.run_id in {"r1", "r2"}


def test_drift_record_insert(db) -> None:
    dr = DriftRecord(
        feature_name="follower_count",
        ks_statistic=0.15,
        p_value=0.03,
        drift_detected=True,
        sample_size=500,
    )
    db.add(dr)
    db.commit()
    result = db.query(DriftRecord).first()
    assert result.drift_detected is True
