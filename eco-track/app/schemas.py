"""Shared Pydantic v2 schemas for Eco-Track request and response bodies."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ActivityInput(BaseModel):
    """Weekly/monthly activity data for carbon footprint estimation."""

    user_id: str = Field(
        default="anonymous", description="User or session identifier", max_length=64
    )
    transport_km: float = Field(
        default=0.0, ge=0, le=5000, description="Weekly driving/transit distance in km"
    )
    flight_hours: float = Field(
        default=0.0, ge=0, le=100, description="Weekly average flight hours"
    )
    electricity_kwh: float = Field(
        default=0.0, ge=0, le=5000, description="Monthly electricity in kWh"
    )
    natural_gas_m3: float = Field(
        default=0.0, ge=0, le=1000, description="Monthly natural gas in m³"
    )
    meat_meals_per_week: float = Field(
        default=0.0, ge=0, le=21, description="Meat-containing meals per week"
    )
    dairy_servings_per_day: float = Field(
        default=0.0, ge=0, le=10, description="Dairy servings per day"
    )
    recycling_rate: float = Field(
        default=0.5, ge=0, le=1, description="Fraction of waste recycled (0–1)"
    )

    @field_validator("user_id")
    @classmethod
    def sanitise_user_id(cls, v: str) -> str:
        """Strip whitespace and reject suspiciously long identifiers."""
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "alice",
                "transport_km": 50,
                "flight_hours": 2,
                "electricity_kwh": 300,
                "natural_gas_m3": 35,
                "meat_meals_per_week": 5,
                "dairy_servings_per_day": 2,
                "recycling_rate": 0.6,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Prediction result returned to the client."""

    predicted_co2_kg: float = Field(description="Estimated annual CO₂ in kg")
    sustainability_score: float = Field(description="Sustainability score 0 (worst) – 100 (best)")
    model_version: str
    input_hash: str = Field(description="MD5 hex of the canonicalised input")
    correlation_id: str | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "predicted_co2_kg": 7342.5,
                "sustainability_score": 42.0,
                "model_version": "1.0.0",
                "input_hash": "a1b2c3d4",
            }
        }
    }


class HealthResponse(BaseModel):
    """Service health check response."""

    status: str
    version: str


class MetricsResponse(BaseModel):
    """Model training metrics response."""

    metrics: dict[str, Any]


class DriftResult(BaseModel):
    """Single-feature KS-test drift result."""

    feature_name: str
    ks_statistic: float
    p_value: float
    drift_detected: bool
    sample_size: int


class DriftResponse(BaseModel):
    """Drift detection response containing results for all features."""

    drift_results: list[DriftResult]
    records_checked: int


class SimilarActivityResponse(BaseModel):
    """Response from the FAISS similarity search endpoint."""

    similar_profiles: list[dict[str, Any]]
    query_co2_kg: float
    distances: list[float]
