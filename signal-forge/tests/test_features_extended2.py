"""Extended tests for signal-forge market regime detection feature transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    MarketCorrelationFeature,
    MomentumFeature,
    VolatilityFeature,
    VolumeRatioFeature,
)


@pytest.fixture
def price_df():
    rng = np.random.default_rng(42)
    n = 60
    close = 100.0 + rng.normal(0, 1, n).cumsum()
    return pd.DataFrame(
        {
            "close": close,
            "volume": rng.integers(50_000, 500_000, n).astype(float),
        }
    )


# ---------------------------------------------------------------------------
# VolatilityFeature
# ---------------------------------------------------------------------------


def test_volatility_adds_column(price_df):
    result = VolatilityFeature(window=10).fit_transform(price_df)
    assert "volatility" in result.columns


def test_volatility_nonnegative(price_df):
    result = VolatilityFeature(window=10).fit_transform(price_df)
    # Drop NaN from rolling window start
    valid = result["volatility"].dropna()
    assert (valid >= 0).all()


def test_volatility_annualised(price_df):
    # Annualised = daily_std * sqrt(252). With big window we get more stable values.
    result = VolatilityFeature(window=20).fit_transform(price_df)
    valid = result["volatility"].dropna()
    # Annualised vol should be > daily std (sqrt(252) > 1)
    daily_std = np.log(price_df["close"] / price_df["close"].shift(1)).std()
    assert valid.mean() == pytest.approx(daily_std * np.sqrt(252), rel=0.3)


# ---------------------------------------------------------------------------
# MomentumFeature
# ---------------------------------------------------------------------------


def test_momentum_adds_column(price_df):
    result = MomentumFeature(window=5).fit_transform(price_df)
    assert "momentum" in result.columns


def test_momentum_pct_change(price_df):
    result = MomentumFeature(window=1).fit_transform(price_df)
    expected = price_df["close"].pct_change(1)
    # Compare non-null values
    valid_idx = result["momentum"].dropna().index
    pd.testing.assert_series_equal(
        result["momentum"][valid_idx],
        expected[valid_idx],
        check_names=False,
        rtol=1e-5,
    )


def test_momentum_shape(price_df):
    result = MomentumFeature(window=10).fit_transform(price_df)
    assert result.shape[0] == len(price_df)


# ---------------------------------------------------------------------------
# VolumeRatioFeature
# ---------------------------------------------------------------------------


def test_volume_ratio_adds_column(price_df):
    result = VolumeRatioFeature(window=10).fit_transform(price_df)
    assert "volume_ratio" in result.columns


def test_volume_ratio_positive(price_df):
    result = VolumeRatioFeature(window=5).fit_transform(price_df)
    valid = result["volume_ratio"].dropna()
    assert (valid > 0).all()


def test_volume_ratio_constant_volume():
    df = pd.DataFrame(
        {
            "close": [100.0] * 20,
            "volume": [1000.0] * 20,
        }
    )
    result = VolumeRatioFeature(window=5).fit_transform(df)
    # Constant volume → ratio ≈ 1.0 after warm-up
    warm = result["volume_ratio"].dropna()
    assert ((warm - 1.0).abs() < 1e-3).all()


# ---------------------------------------------------------------------------
# MarketCorrelationFeature
# ---------------------------------------------------------------------------


def test_market_correlation_no_benchmark(price_df):
    result = MarketCorrelationFeature(window=10).fit_transform(price_df)
    assert "correlation" in result.columns
    assert (result["correlation"] == 0.0).all()


def test_market_correlation_with_benchmark(price_df):
    df = price_df.copy()
    df["market_return"] = df["close"].pct_change().fillna(0)
    result = MarketCorrelationFeature(window=10).fit_transform(df)
    assert "correlation" in result.columns
    valid = result["correlation"].dropna()
    assert valid.abs().le(1.0 + 1e-9).all()
