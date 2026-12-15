"""Extended tests for temporal-pulse multivariate time-series feature engineering."""

from __future__ import annotations

import pandas as pd
import pytest

from app.features import (
    WINDOW_SIZES,
    add_lag_features,
    add_rate_of_change,
    add_rolling_statistics,
    add_time_features,
)


@pytest.fixture
def sensor_df():
    return pd.DataFrame(
        {
            "temperature": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 24.0, 23.0],
            "pressure": [100.0, 101.0, 100.5, 102.0, 103.0, 101.5, 100.0, 99.0],
        }
    )


# ---------------------------------------------------------------------------
# add_rolling_statistics
# ---------------------------------------------------------------------------


def test_add_rolling_statistics_adds_columns(sensor_df):
    result = add_rolling_statistics(sensor_df, ["temperature"])
    for w in WINDOW_SIZES:
        assert f"temperature_roll_mean_{w}" in result.columns
        assert f"temperature_roll_std_{w}" in result.columns
        assert f"temperature_roll_min_{w}" in result.columns
        assert f"temperature_roll_max_{w}" in result.columns


def test_add_rolling_statistics_no_null(sensor_df):
    result = add_rolling_statistics(sensor_df, ["temperature", "pressure"])
    new_cols = [c for c in result.columns if c not in sensor_df.columns]
    assert result[new_cols].isnull().sum().sum() == 0


def test_add_rolling_statistics_multiple_columns(sensor_df):
    result = add_rolling_statistics(sensor_df, ["temperature", "pressure"])
    assert "pressure_roll_mean_5" in result.columns


def test_add_rolling_statistics_min_max_ordering(sensor_df):
    result = add_rolling_statistics(sensor_df, ["temperature"])
    assert (result["temperature_roll_min_5"] <= result["temperature_roll_max_5"]).all()


# ---------------------------------------------------------------------------
# add_lag_features
# ---------------------------------------------------------------------------


def test_add_lag_features_adds_columns(sensor_df):
    from app.features import LAG_STEPS

    result = add_lag_features(sensor_df, ["temperature"])
    for lag in LAG_STEPS:
        assert f"temperature_lag_{lag}" in result.columns


def test_add_lag_features_no_null(sensor_df):
    result = add_lag_features(sensor_df, ["temperature"])
    lag_cols = [c for c in result.columns if "lag" in c]
    assert result[lag_cols].isnull().sum().sum() == 0


def test_add_lag_features_lag1_offset(sensor_df):
    result = add_lag_features(sensor_df, ["temperature"])
    # Row 1: lag_1 should be row 0 value (20.0)
    assert result["temperature_lag_1"].iloc[1] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# add_rate_of_change
# ---------------------------------------------------------------------------


def test_add_rate_of_change_adds_columns(sensor_df):
    result = add_rate_of_change(sensor_df, ["temperature"])
    assert "temperature_roc" in result.columns
    assert "temperature_roc2" in result.columns


def test_add_rate_of_change_no_null(sensor_df):
    result = add_rate_of_change(sensor_df, ["temperature", "pressure"])
    roc_cols = [c for c in result.columns if "_roc" in c]
    assert result[roc_cols].isnull().sum().sum() == 0


def test_add_rate_of_change_values(sensor_df):
    result = add_rate_of_change(sensor_df, ["temperature"])
    # Row 1: 21-20 = 1.0
    assert result["temperature_roc"].iloc[1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# add_time_features
# ---------------------------------------------------------------------------


def test_add_time_features_adds_cyclical_columns():
    df = pd.DataFrame(
        {
            "value": [1.0, 2.0],
            "timestamp": ["2024-01-15 08:00:00", "2024-01-15 20:00:00"],
        }
    )
    result = add_time_features(df, "timestamp")
    for col in ("hour_sin", "hour_cos", "dow_sin", "dow_cos"):
        assert col in result.columns


def test_add_time_features_values_in_range():
    df = pd.DataFrame(
        {
            "value": [1.0] * 24,
            "timestamp": pd.date_range("2024-01-01", periods=24, freq="h"),
        }
    )
    result = add_time_features(df, "timestamp")
    assert result["hour_sin"].between(-1.0, 1.0).all()
    assert result["hour_cos"].between(-1.0, 1.0).all()


def test_add_time_features_missing_column(sensor_df):
    # No timestamp column → no cyclical features added, no error
    result = add_time_features(sensor_df, "timestamp")
    assert "hour_sin" not in result.columns
