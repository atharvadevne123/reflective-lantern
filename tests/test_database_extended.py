"""Extended tests for app.database – model structure and in-memory DB helpers."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import (
    AnomalyLog,
    Base,
    EnergyReading,
    Prediction,
    count_anomalies_by_building,
    get_predictions_by_building,
    get_recent_anomalies,
)


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    _SessionLocal = sessionmaker(bind=engine)
    session = _SessionLocal()
    yield session
    session.close()
    Base.metadata.drop_all(engine)


class TestPredictionModel:
    def test_create_prediction(self, db_session: Session) -> None:
        pred = Prediction(
            carrier="UPS",
            distance_km=100.0,
            weight_kg=5.0,
            route_type="ground",
            hour_of_day=10,
            day_of_week=1,
            predicted_minutes=180.0,
        )
        db_session.add(pred)
        db_session.commit()
        assert pred.id is not None


class TestGetPredictionsByBuilding:
    def test_returns_empty_for_unknown_building(self, db_session: Session) -> None:
        results = get_predictions_by_building(db_session, "UNKNOWN")
        assert results == []


class TestAnomalyLog:
    def test_create_anomaly_log(self, db_session: Session) -> None:
        log = AnomalyLog(
            building_id="B3",
            consumption_kwh=999.0,
            anomaly_score=4.5,
            is_anomaly=True,
        )
        db_session.add(log)
        db_session.commit()
        assert log.id is not None

    def test_get_recent_anomalies(self, db_session: Session) -> None:
        for i in range(5):
            db_session.add(
                AnomalyLog(building_id="B4", consumption_kwh=float(i), anomaly_score=3.0, is_anomaly=True)
            )
        db_session.commit()
        results = get_recent_anomalies(db_session, limit=3)
        assert len(results) <= 3

    def test_count_anomalies_by_building(self, db_session: Session) -> None:
        for _ in range(4):
            db_session.add(
                AnomalyLog(building_id="B5", consumption_kwh=50.0, anomaly_score=3.5, is_anomaly=True)
            )
        db_session.commit()
        count = count_anomalies_by_building(db_session, "B5")
        assert count == 4

    def test_count_zero_for_no_anomalies(self, db_session: Session) -> None:
        count = count_anomalies_by_building(db_session, "NOBODY")
        assert count == 0


class TestEnergyReading:
    def test_create_energy_reading(self, db_session: Session) -> None:
        reading = EnergyReading(
            building_id="B6",
            consumption_kwh=100.0,
            temperature_c=22.5,
            humidity_pct=60.0,
        )
        db_session.add(reading)
        db_session.commit()
        assert reading.id is not None

    @pytest.mark.parametrize(
        "building_id",
        ["office-1", "warehouse-5", "hospital-3"],
    )
    def test_various_building_ids(self, db_session: Session, building_id: str) -> None:
        reading = EnergyReading(building_id=building_id, consumption_kwh=50.0)
        db_session.add(reading)
        db_session.commit()
        assert reading.building_id == building_id
