"""FastAPI application for Eco-Track carbon footprint prediction."""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.database import ActivityRecord, create_tables, get_db
from app.model import get_metrics, predict, train_model
from app.monitoring import log_prediction, run_all_drift_checks

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise DB tables and warm-up model on startup."""
    logger.info("Eco-Track starting up")
    create_tables()
    try:
        train_model()
    except Exception:  # noqa: BLE001
        logger.exception("Model training failed on startup")
    yield
    logger.info("Eco-Track shutting down")


app = FastAPI(
    title="Eco-Track",
    description=(
        "Carbon footprint estimation and sustainability scoring API. "
        "Submit weekly activity data and receive a CO2 prediction and a "
        "0-100 sustainability score."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next: Any) -> Any:
    """Inject a correlation ID into every request/response."""
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Correlation-ID"] = correlation_id
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ── Schemas ──────────────────────────────────────────────────────────────────


class ActivityInput(BaseModel):
    """Weekly activity data used to estimate carbon footprint."""

    user_id: str = Field(default="anonymous", description="User or session identifier")
    transport_km: float = Field(
        default=0.0,
        ge=0,
        le=5000,
        description="Weekly car/bus/train distance in kilometres",
    )
    flight_hours: float = Field(
        default=0.0,
        ge=0,
        le=100,
        description="Weekly average flight hours",
    )
    electricity_kwh: float = Field(
        default=0.0,
        ge=0,
        le=5000,
        description="Monthly electricity consumption in kWh",
    )
    natural_gas_m3: float = Field(
        default=0.0,
        ge=0,
        le=1000,
        description="Monthly natural gas usage in cubic metres",
    )
    meat_meals_per_week: float = Field(
        default=0.0,
        ge=0,
        le=21,
        description="Number of meat-containing meals per week",
    )
    dairy_servings_per_day: float = Field(
        default=0.0,
        ge=0,
        le=10,
        description="Average dairy servings per day",
    )
    recycling_rate: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Fraction of waste recycled (0–1)",
    )

    @field_validator("user_id")
    @classmethod
    def sanitise_user_id(cls, v: str) -> str:
        if len(v) > 64:
            raise ValueError("user_id must be 64 characters or fewer")
        return v.strip()


class PredictionResponse(BaseModel):
    predicted_co2_kg: float
    sustainability_score: float
    model_version: str
    input_hash: str
    correlation_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str


class MetricsResponse(BaseModel):
    metrics: dict[str, Any]


# ── Routes ───────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", version="1.0.0")


@app.get("/version", tags=["Operations"])
def get_version() -> dict[str, str]:
    """Return the API version."""
    return {"version": "1.0.0", "model_version": "1.0.0"}


@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
    summary="Predict annual CO2 footprint",
    description=(
        "Submit weekly/monthly activity data to receive an annual carbon "
        "footprint estimate in kg CO2-equivalent and a sustainability score."
    ),
)
def predict_footprint(
    payload: ActivityInput,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> PredictionResponse:
    """Predict CO2 footprint and sustainability score for a user activity profile."""
    t0 = time.perf_counter()
    raw = payload.model_dump(exclude={"user_id"})
    try:
        result = predict(raw)
    except Exception as exc:
        logger.exception("Prediction error for user %s", payload.user_id)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    latency_ms = (time.perf_counter() - t0) * 1000

    try:
        log_prediction(
            db=db,
            user_id=payload.user_id,
            input_hash=result["input_hash"],
            predicted_co2_kg=result["predicted_co2_kg"],
            sustainability_score=result["sustainability_score"],
            model_version=result["model_version"],
            latency_ms=latency_ms,
        )
        db.add(
            ActivityRecord(
                user_id=payload.user_id,
                activity_type="weekly",
                transport_km=payload.transport_km,
                flight_hours=payload.flight_hours,
                electricity_kwh=payload.electricity_kwh,
                natural_gas_m3=payload.natural_gas_m3,
                meat_meals_per_week=payload.meat_meals_per_week,
                dairy_servings_per_day=payload.dairy_servings_per_day,
                recycling_rate=payload.recycling_rate,
                predicted_co2_kg=result["predicted_co2_kg"],
                sustainability_score=result["sustainability_score"],
                model_version=result["model_version"],
            )
        )
        db.commit()
    except Exception:  # noqa: BLE001
        logger.exception("Failed to persist prediction for user %s", payload.user_id)

    cid = request.headers.get("X-Correlation-ID")
    return PredictionResponse(**result, correlation_id=cid)


@app.get(
    "/api/v1/metrics",
    response_model=MetricsResponse,
    tags=["Operations"],
    summary="Return model training metrics",
)
def model_metrics() -> MetricsResponse:
    """Return the latest model training metrics (R², MAE, CV scores)."""
    return MetricsResponse(metrics=get_metrics())


@app.post("/api/v1/drift", tags=["Operations"], summary="Run drift detection")
def drift_detection(
    db: Annotated[Session, Depends(get_db)],
) -> JSONResponse:
    """Pull the last 500 activity records and run KS-test drift detection."""
    try:
        records = (
            db.query(ActivityRecord).order_by(ActivityRecord.created_at.desc()).limit(500).all()
        )
        raw_records = [
            {
                "transport_km": r.transport_km,
                "flight_hours": r.flight_hours,
                "electricity_kwh": r.electricity_kwh,
                "natural_gas_m3": r.natural_gas_m3,
                "meat_meals_per_week": r.meat_meals_per_week,
                "dairy_servings_per_day": r.dairy_servings_per_day,
                "recycling_rate": r.recycling_rate,
            }
            for r in records
        ]
        drift_results = run_all_drift_checks(db, raw_records)
        return JSONResponse({"drift_results": drift_results, "records_checked": len(records)})
    except Exception as exc:
        logger.exception("Drift check failed")
        raise HTTPException(status_code=500, detail="Drift check failed") from exc


@app.post("/api/v1/retrain", tags=["Operations"], summary="Retrain the model")
def retrain_model() -> JSONResponse:
    """Trigger a model retraining run (synchronous)."""
    try:
        metrics = train_model()
        return JSONResponse({"status": "retrained", "metrics": metrics})
    except Exception as exc:
        logger.exception("Retraining failed")
        raise HTTPException(status_code=500, detail="Retraining failed") from exc
