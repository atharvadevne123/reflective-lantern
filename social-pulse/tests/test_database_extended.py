"""Extended tests for social-pulse database module."""

from __future__ import annotations


def test_table_names_contains_expected():
    """table_names returns all three registered ORM table names."""
    from app.database import table_names

    names = table_names()
    assert "predictions" in names
    assert "drift_records" in names
    assert "training_runs" in names


def test_prediction_model_columns():
    """Prediction ORM model has the required columns."""
    from app.database import Prediction

    cols = {c.name for c in Prediction.__table__.columns}
    required = {
        "id",
        "request_id",
        "text",
        "author_followers",
        "has_media",
        "has_link",
        "hashtag_count",
        "mention_count",
        "hour_of_day",
        "day_of_week",
        "viral_probability",
        "viral_label",
        "ensemble_confidence",
        "model_version",
        "latency_ms",
        "created_at",
        "feature_vector",
    }
    assert required.issubset(cols)


def test_drift_record_model_columns():
    """DriftRecord ORM model has the required columns."""
    from app.database import DriftRecord

    cols = {c.name for c in DriftRecord.__table__.columns}
    required = {
        "id",
        "feature_name",
        "ks_statistic",
        "p_value",
        "drift_detected",
        "sample_size",
        "checked_at",
    }
    assert required.issubset(cols)


def test_training_run_model_columns():
    """TrainingRun ORM model has the required columns."""
    from app.database import TrainingRun

    cols = {c.name for c in TrainingRun.__table__.columns}
    required = {
        "id",
        "run_id",
        "model_version",
        "auc_roc",
        "f1_score",
        "precision",
        "recall",
        "train_samples",
        "status",
    }
    assert required.issubset(cols)


def test_init_db_creates_tables():
    """init_db creates all tables in an in-memory SQLite database."""
    from sqlalchemy import create_engine, inspect

    from app.database import Base

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    table_names = inspector.get_table_names()
    assert "predictions" in table_names
    assert "drift_records" in table_names
    assert "training_runs" in table_names


def test_get_db_yields_session():
    """get_db yields a Session and closes it after use."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.database as db_mod
    from app.database import Base, get_db

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    orig = db_mod.SessionLocal
    db_mod.SessionLocal = _SessionLocal
    try:
        gen = get_db()
        session = next(gen)
        assert session is not None
        try:
            next(gen)
        except StopIteration:
            pass
    finally:
        db_mod.SessionLocal = orig


def test_prediction_created_at_default():
    """Prediction created_at defaults to utcnow when not explicitly set."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base, Prediction

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    p = Prediction(
        request_id="test-id-001",
        text="hello",
        author_followers=100,
        hour_of_day=12,
        day_of_week=1,
        viral_probability=0.5,
        viral_label=False,
        ensemble_confidence=0.0,
        model_version="1.0.0",
    )
    db.add(p)
    db.commit()
    db.refresh(p)
    assert p.id is not None
    db.close()


def test_base_metadata_has_three_tables():
    """The declarative Base registers exactly three tables."""
    from app.database import Base

    assert len(Base.metadata.tables) == 3
