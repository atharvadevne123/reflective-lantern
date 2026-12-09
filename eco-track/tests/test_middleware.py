"""Middleware tests for Eco-Track."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_eco_track.db")
os.environ.setdefault("MODEL_PATH", "/tmp/eco_track_test_model.joblib")
os.environ.setdefault("METRICS_PATH", "/tmp/eco_track_test_metrics.json")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.middleware import RateLimitMiddleware, RequestLoggingMiddleware


@pytest.fixture()
def rate_limited_app():
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, rpm=3)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    return app


def test_rate_limiter_allows_under_limit(rate_limited_app):
    with TestClient(rate_limited_app) as client:
        for _ in range(3):
            resp = client.get("/ping")
            assert resp.status_code == 200


def test_rate_limiter_blocks_over_limit(rate_limited_app):
    with TestClient(rate_limited_app) as client:
        for _ in range(3):
            client.get("/ping")
        resp = client.get("/ping")
        assert resp.status_code == 429


def test_rate_limiter_disabled_when_rpm_zero():
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, rpm=0)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    with TestClient(app) as client:
        for _ in range(10):
            resp = client.get("/ping")
            assert resp.status_code == 200


def test_request_logging_middleware_does_not_affect_response():
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/test")
    def test_route():
        return {"result": 42}

    with TestClient(app) as client:
        resp = client.get("/test")
        assert resp.status_code == 200
        assert resp.json() == {"result": 42}
