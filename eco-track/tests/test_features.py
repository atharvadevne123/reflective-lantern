"""Feature engineering pipeline tests for Eco-Track."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    FEATURE_NAMES,
    EmissionCalculator,
    FeatureSelector,
    RatioFeatures,
    build_feature_pipeline,
    compute_sustainability_score,
    prepare_input,
)


@pytest.fixture()
def sample_df():
    return pd.DataFrame(
        [
            {
                "transport_km": 50.0,
                "flight_hours": 2.0,
                "electricity_kwh": 300.0,
                "natural_gas_m3": 35.0,
                "meat_meals_per_week": 5.0,
                "dairy_servings_per_day": 2.0,
                "recycling_rate": 0.6,
            }
        ]
    )


def test_emission_calculator_adds_columns(sample_df):
    calc = EmissionCalculator()
    result = calc.fit_transform(sample_df)
    for col in ["transport_co2", "flight_co2", "electricity_co2", "gas_co2", "food_co2"]:
        assert col in result.columns


def test_emission_calculator_transport_co2(sample_df):
    calc = EmissionCalculator()
    result = calc.transform(sample_df)
    expected = 50.0 * 0.21
    assert abs(result["transport_co2"].iloc[0] - expected) < 0.01


def test_emission_calculator_flight_co2(sample_df):
    calc = EmissionCalculator()
    result = calc.transform(sample_df)
    expected = 2.0 * 255.0
    assert abs(result["flight_co2"].iloc[0] - expected) < 0.01


def test_ratio_features_sum_to_one(sample_df):
    calc = EmissionCalculator()
    df_with_emissions = calc.transform(sample_df)
    ratio = RatioFeatures()
    result = ratio.transform(df_with_emissions)
    total_ratio = (
        result["food_ratio"].iloc[0]
        + result["energy_ratio"].iloc[0]
        + result["transport_ratio"].iloc[0]
    )
    assert abs(total_ratio - 1.0) < 0.01


def test_feature_selector_output_shape(sample_df):
    calc = EmissionCalculator()
    ratio = RatioFeatures()
    sel = FeatureSelector()
    df1 = calc.transform(sample_df)
    df2 = ratio.transform(df1)
    result = sel.transform(df2)
    assert result.shape == (1, len(FEATURE_NAMES))


def test_full_pipeline_output_is_array(sample_df):
    pipeline = build_feature_pipeline()
    result = pipeline.fit_transform(sample_df)
    assert isinstance(result, np.ndarray)
    assert result.shape[0] == 1


def test_full_pipeline_scales_to_zero_mean():
    rows = [
        {
            "transport_km": i * 10,
            "flight_hours": i * 0.5,
            "electricity_kwh": 300 + i * 20,
            "natural_gas_m3": 30 + i,
            "meat_meals_per_week": i,
            "dairy_servings_per_day": i * 0.3,
            "recycling_rate": 0.5,
        }
        for i in range(20)
    ]
    pipeline = build_feature_pipeline()
    result = pipeline.fit_transform(pd.DataFrame(rows))
    # After StandardScaler the column means should be near 0
    assert abs(result.mean(axis=0)).max() < 0.1


def test_prepare_input_returns_dataframe():
    df = prepare_input({"transport_km": 30.0})
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1


def test_prepare_input_fills_defaults():
    df = prepare_input({})
    for col in ["transport_km", "flight_hours", "electricity_kwh"]:
        assert col in df.columns
        assert df[col].iloc[0] == 0.0


@pytest.mark.parametrize(
    "co2,expected_min,expected_max",
    [
        (500, 90, 100),
        (5000, 50, 69),
        (20000, 0, 29),
    ],
)
def test_sustainability_score_range(co2, expected_min, expected_max):
    score = compute_sustainability_score(co2)
    assert expected_min <= score <= expected_max


def test_sustainability_score_decreases_monotonically():
    co2_values = [1000, 3000, 5500, 8000, 12000]
    scores = [compute_sustainability_score(c) for c in co2_values]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
