"""Third extended batch of tests for signal-forge data utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.data_utils import (
    compute_log_returns,
    fill_missing_ohlcv,
    validate_ohlcv_frame,
    winsorise,
    zscore_normalise,
)


class TestFillMissingOhlcv:
    def test_no_nans_unchanged(self):
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0], "volume": [100.0, 200.0, 300.0]})
        result = fill_missing_ohlcv(df)
        pd.testing.assert_frame_equal(result, df)

    def test_forward_fills_nan(self):
        df = pd.DataFrame({"close": [1.0, None, 3.0], "volume": [100.0, 200.0, 300.0]})
        result = fill_missing_ohlcv(df)
        assert result["close"].iloc[1] == pytest.approx(1.0)

    def test_does_not_mutate_original(self):
        df = pd.DataFrame({"close": [1.0, None, 3.0]})
        fill_missing_ohlcv(df)
        assert pd.isna(df["close"].iloc[1])

    def test_non_ohlcv_col_untouched(self):
        df = pd.DataFrame({"close": [1.0, 2.0], "other": [None, None]})
        result = fill_missing_ohlcv(df)
        assert pd.isna(result["other"].iloc[0])


class TestComputeLogReturns:
    def test_first_element_nan(self):
        prices = pd.Series([10.0, 11.0, 12.0])
        result = compute_log_returns(prices)
        assert pd.isna(result.iloc[0])

    def test_positive_return_positive_log_return(self):
        prices = pd.Series([10.0, 11.0])
        result = compute_log_returns(prices)
        assert result.iloc[1] > 0

    def test_negative_return_negative_log_return(self):
        prices = pd.Series([11.0, 10.0])
        result = compute_log_returns(prices)
        assert result.iloc[1] < 0

    def test_flat_prices_zero_return(self):
        prices = pd.Series([10.0, 10.0, 10.0])
        result = compute_log_returns(prices)
        assert result.iloc[1] == pytest.approx(0.0)

    def test_length_preserved(self):
        prices = pd.Series([1.0, 2.0, 3.0, 4.0])
        result = compute_log_returns(prices)
        assert len(result) == len(prices)


class TestWinsorise:
    def test_clips_extremes(self):
        series = pd.Series(range(100))
        result = winsorise(series, 0.1, 0.9)
        assert result.min() >= series.quantile(0.1)
        assert result.max() <= series.quantile(0.9)

    def test_middle_values_unchanged(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = winsorise(series, 0.1, 0.9)
        assert result.iloc[2] == pytest.approx(3.0)

    def test_all_same_values(self):
        series = pd.Series([5.0] * 10)
        result = winsorise(series)
        assert (result == 5.0).all()

    def test_returns_series(self):
        result = winsorise(pd.Series([1.0, 2.0, 3.0]))
        assert isinstance(result, pd.Series)


class TestZscoreNormalise:
    def test_mean_zero(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = zscore_normalise(series)
        assert result.mean() == pytest.approx(0.0, abs=1e-10)

    def test_std_one(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = zscore_normalise(series)
        assert result.std() == pytest.approx(1.0, rel=1e-6)

    def test_constant_series_zeros(self):
        series = pd.Series([3.0, 3.0, 3.0])
        result = zscore_normalise(series)
        assert (result == 0.0).all()

    def test_returns_series(self):
        result = zscore_normalise(pd.Series([1.0, 2.0, 3.0]))
        assert isinstance(result, pd.Series)

    def test_length_preserved(self):
        series = pd.Series(range(10))
        result = zscore_normalise(series.astype(float))
        assert len(result) == 10


class TestValidateOhlcvFrame:
    def test_valid_frame(self):
        df = pd.DataFrame({"close": [1.0, 2.0], "volume": [100.0, 200.0]})
        assert validate_ohlcv_frame(df) == []

    def test_missing_close_col(self):
        df = pd.DataFrame({"volume": [100.0]})
        errors = validate_ohlcv_frame(df)
        assert any("close" in e for e in errors)

    def test_missing_volume_col(self):
        df = pd.DataFrame({"close": [1.0]})
        errors = validate_ohlcv_frame(df)
        assert any("volume" in e for e in errors)

    def test_negative_close_error(self):
        df = pd.DataFrame({"close": [-1.0, 2.0], "volume": [100.0, 200.0]})
        errors = validate_ohlcv_frame(df)
        assert any("close" in e for e in errors)

    def test_zero_close_error(self):
        df = pd.DataFrame({"close": [0.0, 1.0], "volume": [100.0, 200.0]})
        errors = validate_ohlcv_frame(df)
        assert any("close" in e for e in errors)

    def test_negative_volume_error(self):
        df = pd.DataFrame({"close": [1.0, 2.0], "volume": [-10.0, 200.0]})
        errors = validate_ohlcv_frame(df)
        assert any("volume" in e for e in errors)

    def test_zero_volume_valid(self):
        df = pd.DataFrame({"close": [1.0], "volume": [0.0]})
        errors = validate_ohlcv_frame(df)
        assert not any("volume" in e for e in errors)
