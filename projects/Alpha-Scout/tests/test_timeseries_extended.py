"""Extended time series analysis tests for Alpha-Scout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.timeseries import compute_exponential_smoothing, forecast_next_return, rolling_z_score


@pytest.fixture
def price_series() -> pd.Series:
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.randn(200) * 0.5)
    return pd.Series(prices, name="close")


def test_exponential_smoothing_same_length(price_series):
    result = compute_exponential_smoothing(price_series)
    assert len(result) == len(price_series)


def test_exponential_smoothing_first_value_equal(price_series):
    result = compute_exponential_smoothing(price_series)
    assert result.iloc[0] == pytest.approx(price_series.iloc[0])


def test_exponential_smoothing_alpha_zero_keeps_first(price_series):
    result = compute_exponential_smoothing(price_series, alpha=0.0)
    assert all(v == pytest.approx(price_series.iloc[0]) for v in result)


def test_exponential_smoothing_alpha_one_equals_original(price_series):
    result = compute_exponential_smoothing(price_series, alpha=1.0)
    for orig, smooth in zip(price_series, result, strict=False):
        assert orig == pytest.approx(smooth)


def test_rolling_z_score_same_length(price_series):
    result = rolling_z_score(price_series, window=20)
    assert len(result) == len(price_series)


def test_rolling_z_score_first_values_nan(price_series):
    result = rolling_z_score(price_series, window=20)
    assert result.iloc[:19].isna().all()


def test_rolling_z_score_bounded_for_normal_data(price_series):
    result = rolling_z_score(price_series, window=20)
    valid = result.dropna()
    assert (valid.abs() < 10).all()


def test_forecast_next_return_returns_dict(price_series):
    result = forecast_next_return(price_series)
    assert isinstance(result, dict)


def test_forecast_next_return_has_required_keys(price_series):
    result = forecast_next_return(price_series)
    for key in ["forecast_return", "lower_bound", "upper_bound"]:
        assert key in result, f"Missing key: {key}"


def test_forecast_next_return_lower_le_upper(price_series):
    result = forecast_next_return(price_series)
    assert result["lower_bound"] <= result["upper_bound"]


def test_forecast_next_return_short_series():
    short = pd.Series([100.0, 101.0, 102.0])
    result = forecast_next_return(short)
    assert result["forecast_return"] == 0.0
    assert result["lower_bound"] == -0.05
    assert result["upper_bound"] == 0.05


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.9])
def test_exponential_smoothing_various_alphas(price_series, alpha):
    result = compute_exponential_smoothing(price_series, alpha=alpha)
    assert len(result) == len(price_series)
    assert not result.isna().any()


@pytest.mark.parametrize("window", [5, 10, 20, 50])
def test_rolling_z_score_various_windows(price_series, window):
    result = rolling_z_score(price_series, window=window)
    assert len(result) == len(price_series)
    assert result.iloc[: window - 1].isna().all()


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_forecast_various_horizons(price_series, horizon):
    result = forecast_next_return(price_series, horizon=horizon)
    assert result["lower_bound"] <= result["upper_bound"]
