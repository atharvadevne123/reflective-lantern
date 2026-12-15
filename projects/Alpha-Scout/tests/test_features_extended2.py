"""Extended tests for Alpha-Scout stock feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import StockFeatureEngineer


@pytest.fixture
def ohlcv_df():
    rng = np.random.default_rng(42)
    n = 60
    close = 100.0 + rng.normal(0, 2, n).cumsum()
    return pd.DataFrame(
        {
            "open": close * (1 + rng.uniform(-0.005, 0.005, n)),
            "high": close * (1 + rng.uniform(0, 0.02, n)),
            "low": close * (1 - rng.uniform(0, 0.02, n)),
            "close": close,
            "volume": rng.integers(100_000, 1_000_000, n).astype(float),
        }
    )


# ---------------------------------------------------------------------------
# StockFeatureEngineer
# ---------------------------------------------------------------------------


def test_stock_feature_engineer_adds_lag_returns(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    for lag in [1, 3, 5, 10, 20]:
        assert f"return_lag_{lag}" in result.columns


def test_stock_feature_engineer_adds_rolling_stats(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    for window in [5, 10, 20]:
        assert f"rolling_mean_{window}" in result.columns
        assert f"rolling_std_{window}" in result.columns


def test_stock_feature_engineer_adds_rsi(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert "rsi_14" in result.columns


def test_stock_feature_engineer_adds_macd(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert "macd" in result.columns
    assert "macd_signal" in result.columns
    assert "macd_hist" in result.columns


def test_stock_feature_engineer_no_null(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert result.isnull().sum().sum() == 0


def test_stock_feature_engineer_excludes_raw_cols(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    for raw in ("open", "high", "low", "close", "volume"):
        assert raw not in result.columns


def test_stock_feature_engineer_rsi_range(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert result["rsi_14"].between(0.0, 100.0).all()


def test_stock_feature_engineer_high_low_ratio_positive(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert (result["high_low_ratio"] >= 0).all()


def test_stock_feature_engineer_pe_ratio_default(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert "pe_ratio" in result.columns
    assert (result["pe_ratio"] == 15.0).all()


def test_stock_feature_engineer_pe_ratio_from_data():
    rng = np.random.default_rng(1)
    n = 40
    close = 100.0 + rng.normal(0, 1, n).cumsum()
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.ones(n) * 100_000,
            "pe_ratio": rng.uniform(10, 30, n),
        }
    )
    result = StockFeatureEngineer().fit_transform(df)
    assert "pe_ratio" in result.columns
    assert not (result["pe_ratio"] == 15.0).all()


def test_stock_feature_engineer_volatility_columns(ohlcv_df):
    result = StockFeatureEngineer().fit_transform(ohlcv_df)
    assert "volatility_5" in result.columns
    assert "volatility_20" in result.columns
