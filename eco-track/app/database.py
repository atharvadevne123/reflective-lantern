"""SQLAlchemy models and session management for Eco-Track."""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from datetime import UTC, datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./eco_track.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {},
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class ActivityRecord(Base):
    """Stores individual carbon-footprint activity records."""

    __tablename__ = "activity_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(64), index=True, nullable=False)
    activity_type = Column(String(32), nullable=False)
    transport_km = Column(Float, default=0.0)
    flight_hours = Column(Float, default=0.0)
    electricity_kwh = Column(Float, default=0.0)
    natural_gas_m3 = Column(Float, default=0.0)
    meat_meals_per_week = Column(Float, default=0.0)
    dairy_servings_per_day = Column(Float, default=0.0)
    recycling_rate = Column(Float, default=0.0)
    predicted_co2_kg = Column(Float, nullable=True)
    sustainability_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)
    model_version = Column(String(16), default="1.0.0")


class PredictionLog(Base):
    """Audit log for every prediction request."""

    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(64), index=True)
    input_hash = Column(String(64))
    predicted_co2_kg = Column(Float)
    sustainability_score = Column(Float)
    model_version = Column(String(16))
    latency_ms = Column(Float)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)
    extra = Column(Text, default="{}")


class DriftReport(Base):
    """Stores KS-test drift detection results."""

    __tablename__ = "drift_reports"

    id = Column(Integer, primary_key=True, index=True)
    feature_name = Column(String(64))
    ks_statistic = Column(Float)
    p_value = Column(Float)
    drift_detected = Column(Integer, default=0)
    sample_size = Column(Integer)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), index=True)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and ensure it is closed after use."""
    db = SessionLocal()
    try:
        yield db
    except Exception:  # noqa: BLE001
        logger.exception("Database session error")
        db.rollback()
        raise
    finally:
        db.close()


def create_tables() -> None:
    """Create all database tables."""
    logger.info("Creating database tables")
    Base.metadata.create_all(bind=engine)
