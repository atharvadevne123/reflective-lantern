"""Feature engineering pipeline for carbon footprint prediction."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Emission factors (kg CO2-equivalent per unit)
EMISSION_FACTORS = {
    "car_km": 0.21,  # kg CO2 per km (average petrol car)
    "bus_km": 0.089,  # kg CO2 per km
    "train_km": 0.041,  # kg CO2 per km
    "flight_hour": 255.0,  # kg CO2 per flight hour (short-haul average)
    "electricity_kwh": 0.233,  # kg CO2 per kWh (global average grid)
    "natural_gas_m3": 1.9,  # kg CO2 per m3
    "beef_meal": 6.6,  # kg CO2 per meal
    "dairy_serving": 0.72,  # kg CO2 per serving
    "recycling_saved": 0.5,  # kg CO2 saved per recycling_rate unit
}

FEATURE_NAMES = [
    "transport_co2",
    "flight_co2",
    "electricity_co2",
    "gas_co2",
    "food_co2",
    "recycling_offset",
    "total_raw_co2",
    "food_ratio",
    "energy_ratio",
    "transport_ratio",
]


class EmissionCalculator(BaseEstimator, TransformerMixin):
    """Compute raw CO2 emissions from raw activity inputs."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> EmissionCalculator:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add emission columns derived from activity measurements."""
        df = X.copy()
        ef = EMISSION_FACTORS
        df["transport_co2"] = df.get("transport_km", pd.Series(0, index=df.index)) * ef["car_km"]
        df["flight_co2"] = df.get("flight_hours", pd.Series(0, index=df.index)) * ef["flight_hour"]
        df["electricity_co2"] = (
            df.get("electricity_kwh", pd.Series(0, index=df.index)) * ef["electricity_kwh"]
        )
        df["gas_co2"] = (
            df.get("natural_gas_m3", pd.Series(0, index=df.index)) * ef["natural_gas_m3"]
        )
        df["food_co2"] = (
            df.get("meat_meals_per_week", pd.Series(0, index=df.index)) * ef["beef_meal"]
            + df.get("dairy_servings_per_day", pd.Series(0, index=df.index))
            * ef["dairy_serving"]
            * 7
        )
        df["recycling_offset"] = (
            df.get("recycling_rate", pd.Series(0, index=df.index)) * ef["recycling_saved"]
        )
        return df


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Add ratio features capturing the share of each emission category."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> RatioFeatures:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        total = (
            df["transport_co2"]
            + df["flight_co2"]
            + df["electricity_co2"]
            + df["gas_co2"]
            + df["food_co2"]
        ).clip(lower=1e-6)
        df["total_raw_co2"] = total
        df["food_ratio"] = df["food_co2"] / total
        df["energy_ratio"] = (df["electricity_co2"] + df["gas_co2"]) / total
        df["transport_ratio"] = (df["transport_co2"] + df["flight_co2"]) / total
        return df


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Select the final feature columns used for modelling."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names or FEATURE_NAMES

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureSelector:
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.feature_names].values


def build_feature_pipeline() -> Pipeline:
    """Return the full sklearn feature-engineering pipeline."""
    return Pipeline(
        [
            ("emission_calc", EmissionCalculator()),
            ("ratio_features", RatioFeatures()),
            ("selector", FeatureSelector()),
            ("scaler", StandardScaler()),
        ]
    )


def prepare_input(raw: dict[str, float]) -> pd.DataFrame:
    """Convert a single prediction request dict into a one-row DataFrame."""
    defaults = {
        "transport_km": 0.0,
        "flight_hours": 0.0,
        "electricity_kwh": 0.0,
        "natural_gas_m3": 0.0,
        "meat_meals_per_week": 0.0,
        "dairy_servings_per_day": 0.0,
        "recycling_rate": 0.0,
    }
    merged = {**defaults, **{k: float(v) for k, v in raw.items() if k in defaults}}
    return pd.DataFrame([merged])


def compute_sustainability_score(co2_kg: float) -> float:
    """Map predicted CO2 kg to a 0-100 sustainability score (higher = greener).

    Benchmarks (annual kg CO2 per person):
      < 2000  -> 90-100 (outstanding)
      2000-4000 -> 70-89
      4000-6000 -> 50-69
      6000-9000 -> 30-49
      >= 9000  -> 0-29
    """
    thresholds = [(2000, 100), (4000, 89), (6000, 69), (9000, 49)]
    for limit, max_score in thresholds:
        if co2_kg < limit:
            prev_limit = (
                0 if limit == 2000 else thresholds[thresholds.index((limit, max_score)) - 1][0]
            )
            prev_max = (
                100 if limit == 2000 else thresholds[thresholds.index((limit, max_score)) - 1][1]
            )
            ratio = (co2_kg - prev_limit) / (limit - prev_limit)
            return round(max(0.0, prev_max - ratio * (prev_max - max_score)), 1)
    return max(0.0, round(29.0 - (co2_kg - 9000) / 1000, 1))
