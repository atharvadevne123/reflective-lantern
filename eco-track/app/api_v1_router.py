"""API v1 router for Eco-Track — prediction, recommendations, benchmarks, and similarity."""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.benchmark import compare_to_benchmarks, reduction_pathway
from app.database import ActivityRecord, get_db
from app.faiss_index import get_activity_index
from app.model import get_metrics, predict, train_model
from app.monitoring import log_prediction, run_all_drift_checks
from app.recommendations import get_recommendations
from app.schemas import (
    ActivityInput,
    HealthResponse,
    MetricsResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["v1"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict annual CO2 footprint",
)
def predict_footprint(
    payload: ActivityInput,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> PredictionResponse:
    """Predict annual CO2 footprint and sustainability score for an activity profile."""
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
        idx = get_activity_index()
        idx.add([raw])
    except Exception:
        logger.exception("Failed to persist prediction or update FAISS index")

    cid = request.headers.get("X-Correlation-ID")
    return PredictionResponse(**result, correlation_id=cid)


@router.get("/metrics", response_model=MetricsResponse, summary="Return model metrics")
def model_metrics() -> MetricsResponse:
    """Return the latest model training metrics."""
    return MetricsResponse(metrics=get_metrics())


@router.post("/drift", summary="Run KS-test drift detection")
def drift_detection(db: Annotated[Session, Depends(get_db)]) -> JSONResponse:
    """Check the last 500 activity records for data drift using KS tests."""
    try:
        records = (
            db.query(ActivityRecord)
            .order_by(ActivityRecord.created_at.desc())
            .limit(500)
            .all()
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
        raise HTTPException(status_code=500, detail="Drift check failed") from exc


@router.post("/retrain", summary="Trigger model retraining")
def retrain() -> JSONResponse:
    """Trigger a synchronous model retraining run."""
    try:
        metrics = train_model()
        return JSONResponse({"status": "retrained", "metrics": metrics})
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Retraining failed") from exc


@router.post("/recommend", summary="Get personalised CO2 reduction recommendations")
def recommend(payload: ActivityInput) -> JSONResponse:
    """Return personalised CO2 reduction recommendations sorted by impact."""
    raw = payload.model_dump(exclude={"user_id"})
    recs = get_recommendations(raw)
    return JSONResponse({"recommendations": recs})


@router.post("/benchmark", summary="Benchmark CO2 against regional averages")
def benchmark(payload: ActivityInput) -> JSONResponse:
    """Compare predicted CO2 against regional averages and the Paris Agreement target."""
    raw = payload.model_dump(exclude={"user_id"})
    try:
        result = predict(raw)
        co2 = result["predicted_co2_kg"]
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    comparison = compare_to_benchmarks(co2)
    pathway = reduction_pathway(co2)
    return JSONResponse({
        "predicted_co2_kg": co2,
        "benchmark_comparison": comparison,
        "reduction_pathway_10y": pathway,
    })


@router.post("/similar", summary="Find similar activity profiles via FAISS")
def find_similar(payload: ActivityInput) -> JSONResponse:
    """Return the 5 most similar activity profiles from the FAISS index."""
    raw = payload.model_dump(exclude={"user_id"})
    idx = get_activity_index()
    similar, distances = idx.search(raw, k=5)
    return JSONResponse({"similar_profiles": similar, "distances": distances})
