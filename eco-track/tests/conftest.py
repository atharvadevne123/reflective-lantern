"""Pytest fixtures for Eco-Track tests."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_eco_track.db")
os.environ.setdefault("MODEL_PATH", "/tmp/eco_track_test_model.joblib")
os.environ.setdefault("METRICS_PATH", "/tmp/eco_track_test_metrics.json")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app

TEST_DATABASE_URL = "sqlite:///./test_eco_track.db"

engine = create_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(scope="session", autouse=True)
def setup_database():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def db_session():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def client():
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture()
def sample_activity():
    return {
        "user_id": "test_user",
        "transport_km": 50.0,
        "flight_hours": 2.0,
        "electricity_kwh": 300.0,
        "natural_gas_m3": 35.0,
        "meat_meals_per_week": 5.0,
        "dairy_servings_per_day": 2.0,
        "recycling_rate": 0.6,
    }


@pytest.fixture()
def low_carbon_activity():
    return {
        "user_id": "green_user",
        "transport_km": 5.0,
        "flight_hours": 0.0,
        "electricity_kwh": 100.0,
        "natural_gas_m3": 5.0,
        "meat_meals_per_week": 0.0,
        "dairy_servings_per_day": 0.5,
        "recycling_rate": 0.95,
    }


@pytest.fixture()
def high_carbon_activity():
    return {
        "user_id": "heavy_user",
        "transport_km": 500.0,
        "flight_hours": 10.0,
        "electricity_kwh": 1200.0,
        "natural_gas_m3": 150.0,
        "meat_meals_per_week": 21.0,
        "dairy_servings_per_day": 8.0,
        "recycling_rate": 0.0,
    }
