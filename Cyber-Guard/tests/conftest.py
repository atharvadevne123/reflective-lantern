"""Pytest fixtures and test database setup for Cyber-Guard."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base, get_db
from app.main import app


@pytest.fixture(scope="session")
def test_engine() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite:///./test_cyber_guard.db", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    import os

    if os.path.exists("test_cyber_guard.db"):
        os.remove("test_cyber_guard.db")


@pytest.fixture
def db_session(test_engine: Engine) -> Generator[Session, None, None]:
    """Yield a session against a clean database.

    ``log_prediction`` commits, so rolling back is not enough to isolate
    tests — every table is truncated on teardown.
    """
    SessionFactory = sessionmaker(bind=test_engine)
    session = SessionFactory()
    yield session
    session.rollback()
    for table in reversed(Base.metadata.sorted_tables):
        session.execute(table.delete())
    session.commit()
    session.close()


@pytest.fixture
def client(db_session: Session) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def sample_request_payload() -> dict[str, Any]:
    return {
        "src_bytes": 491,
        "dst_bytes": 0,
        "duration": 0.0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
    }


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "src_bytes": 100.0,
                "dst_bytes": 200.0,
                "duration": 1.0,
                "protocol_type": "tcp",
                "service": "http",
                "flag": "SF",
            }
        ]
    )
