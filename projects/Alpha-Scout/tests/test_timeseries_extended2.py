"""Extended tests for Alpha-Scout app/timeseries.py (batch 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.timeseries import (
    compute_exponential_smoothing,
    forecast_next_return,
    rolling_z_score,
)


class TestComputeExponentialSmoothing:
    def _make_series(self, n: int = 20) -> pd.Series:
        return pd.Series([float(i) for i in range(n)])

    def test_output_length_matches_input(self) -> None:
        s = self._make_series()
        result = compute_exponential_smoothing(s)
        assert len(result) == len(s)

    def test_first_value_unchanged(self) -> None:
        s = self._make_series()
        result = compute_exponential_smoothing(s)
        assert result.iloc[0] == pytest.approx(s.iloc[0])

    def test_index_preserved(self) -> None:
        s = self._make_series()
        result = compute_exponential_smoothing(s)
        pd.testing.assert_index_equal(result.index, s.index)

    def test_smoothed_between_min_max(self) -> None:
        s = pd.Series([10.0, 20.0, 10.0, 20.0, 10.0])
        result = compute_exponential_smoothing(s, alpha=0.5)
        assert result.min() >= s.min()
        assert result.max() <= s.max()

    def test_alpha_one_equals_original(self) -> None:
        s = self._make_series()
        result = compute_exponential_smoothing(s, alpha=1.0)
        for i, (r, v) in enumerate(zip(result, s, strict=False)):
            assert r == pytest.approx(v), f"index {i}"

    @pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
    def test_various_alphas_no_nan(self, alpha: float) -> None:
        s = self._make_series()
        result = compute_exponential_smoothing(s, alpha=alpha)
        assert not result.isna().any()


class TestRollingZScore:
    def _make_series(self, n: int = 50) -> pd.Series:
        rng = np.random.default_rng(42)
        return pd.Series(rng.normal(100, 10, n).tolist())

    def test_output_length_matches_input(self) -> None:
        s = self._make_series()
        result = rolling_z_score(s)
        assert len(result) == len(s)

    def test_first_window_minus_one_are_nan(self) -> None:
        s = self._make_series()
        result = rolling_z_score(s, window=10)
        assert result.iloc[:9].isna().all()

    def test_values_after_window_finite(self) -> None:
        s = self._make_series()
        result = rolling_z_score(s, window=10)
        assert result.iloc[10:].notna().all()

    def test_constant_series_produces_nan_after_window(self) -> None:
        s = pd.Series([5.0] * 30)
        result = rolling_z_score(s, window=10)
        assert result.iloc[10:].isna().all()

    def test_index_preserved(self) -> None:
        s = self._make_series()
        result = rolling_z_score(s)
        pd.testing.assert_index_equal(result.index, s.index)


class TestForecastNextReturn:
    def _make_prices(self, n: int = 50, slope: float = 1.0) -> pd.Series:
        return pd.Series([100.0 + slope * i for i in range(n)])

    def test_has_all_keys(self) -> None:
        prices = self._make_prices()
        result = forecast_next_return(prices)
        for key in ("forecast_return", "lower_bound", "upper_bound"):
            assert key in result

    def test_insufficient_data_returns_defaults(self) -> None:
        prices = pd.Series([100.0, 101.0, 102.0])
        result = forecast_next_return(prices)
        assert result["forecast_return"] == 0.0
        assert result["lower_bound"] == -0.05
        assert result["upper_bound"] == 0.05

    def test_lower_le_forecast_le_upper(self) -> None:
        prices = self._make_prices()
        result = forecast_next_return(prices)
        assert result["lower_bound"] <= result["forecast_return"] <= result["upper_bound"]

    def test_rising_prices_positive_forecast(self) -> None:
        prices = self._make_prices(slope=1.0)
        result = forecast_next_return(prices)
        assert result["forecast_return"] >= 0.0

    def test_falling_prices_negative_forecast(self) -> None:
        prices = self._make_prices(slope=-1.0)
        result = forecast_next_return(prices, horizon=5)
        assert result["forecast_return"] <= 0.0

    @pytest.mark.parametrize("horizon", [1, 5, 10])
    def test_various_horizons_valid(self, horizon: int) -> None:
        prices = self._make_prices()
        result = forecast_next_return(prices, horizon=horizon)
        assert isinstance(result["forecast_return"], float)
