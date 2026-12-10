"""Extended feature engineering tests for Alpha-Scout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import FEATURE_COLUMNS, StockFeatureEngineer, make_sample_ohlcv


@pytest.fixture
def engineer() -> StockFeatureEngineer:
    eng = StockFeatureEngineer()
    df = make_sample_ohlcv(100, ticker="TEST")
    eng.fit(df)
    return eng


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    return make_sample_ohlcv(200, ticker="AAPL")


def test_make_sample_ohlcv_has_required_columns(sample_ohlcv):
    for col in ["open", "high", "low", "close", "volume"]:
        assert col in sample_ohlcv.columns


def test_make_sample_ohlcv_positive_prices(sample_ohlcv):
    for col in ["open", "high", "low", "close"]:
        assert (sample_ohlcv[col] > 0).all()


def test_make_sample_ohlcv_positive_volume(sample_ohlcv):
    assert (sample_ohlcv["volume"] > 0).all()


def test_make_sample_ohlcv_high_gte_low(sample_ohlcv):
    assert (sample_ohlcv["high"] >= sample_ohlcv["low"]).all()


def test_engineer_transform_returns_dataframe(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    assert isinstance(result, pd.DataFrame)


def test_engineer_transform_has_feature_columns(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    for col in FEATURE_COLUMNS:
        assert col in result.columns, f"Missing feature column: {col}"


def test_engineer_transform_no_inf_values(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        assert not np.isinf(result[col].dropna()).any(), f"Inf values in {col}"


def test_engineer_rsi_in_valid_range(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    rsi_col = result["rsi_14"].dropna()
    assert (rsi_col >= 0).all() and (rsi_col <= 100).all()


def test_engineer_volume_ratio_non_negative(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    vol_ratio = result["volume_ratio"].dropna()
    assert (vol_ratio >= 0).all()


def test_engineer_fitted_flag(engineer):
    assert engineer._fitted is True


def test_engineer_fit_returns_self(sample_ohlcv):
    eng = StockFeatureEngineer()
    result = eng.fit(sample_ohlcv)
    assert result is eng


def test_make_sample_ohlcv_different_tickers_different_data():
    df1 = make_sample_ohlcv(50, ticker="AAPL")
    df2 = make_sample_ohlcv(50, ticker="MSFT")
    assert not df1["close"].equals(df2["close"])


@pytest.mark.parametrize("n_rows", [50, 100, 200, 300])
def test_make_sample_ohlcv_correct_length(n_rows):
    df = make_sample_ohlcv(n_rows, ticker="TEST")
    assert len(df) == n_rows


def test_engineer_macd_signal_computed(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    assert "macd_signal" in result.columns


def test_engineer_bollinger_bands_computed(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    assert "bb_upper" in result.columns or "rolling_std_20" in result.columns


def test_engineer_lag_features_computed(engineer, sample_ohlcv):
    result = engineer.transform(sample_ohlcv)
    lag_cols = [c for c in result.columns if c.startswith("return_lag_")]
    assert len(lag_cols) >= 3
