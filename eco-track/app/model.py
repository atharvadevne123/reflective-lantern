"""ML model: XGBoost + RandomForest ensemble for CO2 footprint prediction."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

from app.features import build_feature_pipeline, compute_sustainability_score, prepare_input

logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/tmp/eco_track_model.joblib"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", "/tmp/eco_track_metrics.json"))
MODEL_VERSION = "1.0.0"


def _build_estimator() -> VotingRegressor:
    """Return an untrained XGBoost + RandomForest voting ensemble."""
    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    return VotingRegressor([("xgb", xgb), ("rf", rf)])


def _generate_training_data(n: int = 2000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic training data with realistic emission profiles."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "transport_km": rng.exponential(scale=25, size=n).clip(0, 300),
            "flight_hours": rng.exponential(scale=1.5, size=n).clip(0, 20),
            "electricity_kwh": rng.normal(loc=350, scale=120, size=n).clip(50, 1200),
            "natural_gas_m3": rng.normal(loc=40, scale=20, size=n).clip(0, 200),
            "meat_meals_per_week": rng.uniform(0, 14, size=n),
            "dairy_servings_per_day": rng.uniform(0, 5, size=n),
            "recycling_rate": rng.uniform(0, 1, size=n),
        }
    )
    # Synthetic target: weighted sum of emission components + noise
    targets = (
        df["transport_km"] * 0.21 * 52
        + df["flight_hours"] * 255.0
        + df["electricity_kwh"] * 12 * 0.233
        + df["natural_gas_m3"] * 12 * 1.9
        + df["meat_meals_per_week"] * 52 * 6.6
        + df["dairy_servings_per_day"] * 365 * 0.72
        - df["recycling_rate"] * 200
        + rng.normal(0, 150, size=n)
    ).clip(100, 25000)
    return df, targets.values


def train_model() -> dict[str, Any]:
    """Train the ensemble, run 5-fold CV, persist model and metrics."""
    logger.info("Starting model training")
    df, y = _generate_training_data()
    pipeline = build_feature_pipeline()
    X = pipeline.fit_transform(df)

    estimator = _build_estimator()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(estimator, X, y, cv=cv, scoring="r2", n_jobs=-1)

    estimator.fit(X, y)
    y_pred = estimator.predict(X)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    metrics: dict[str, Any] = {
        "version": MODEL_VERSION,
        "train_samples": len(y),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "estimator": estimator}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logger.info("Model saved to %s — R² %.4f", MODEL_PATH, r2)
    return metrics


def load_model() -> dict[str, Any]:
    """Load persisted model; train fresh if not found."""
    if not MODEL_PATH.exists():
        logger.info("No saved model found; training now")
        train_model()
    return joblib.load(MODEL_PATH)


def predict(raw_input: dict[str, float]) -> dict[str, float]:
    """Return predicted CO2 kg and sustainability score for a single request."""
    model_bundle = load_model()
    pipeline = model_bundle["pipeline"]
    estimator = model_bundle["estimator"]

    df = prepare_input(raw_input)
    X = pipeline.transform(df)
    co2_kg = float(estimator.predict(X)[0])
    score = compute_sustainability_score(co2_kg)

    return {
        "predicted_co2_kg": round(co2_kg, 2),
        "sustainability_score": score,
        "model_version": MODEL_VERSION,
        "input_hash": hashlib.md5(json.dumps(raw_input, sort_keys=True).encode()).hexdigest()[:16],
    }


def get_metrics() -> dict[str, Any]:
    """Return the last saved training metrics."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}
