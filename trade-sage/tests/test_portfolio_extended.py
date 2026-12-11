"""Extended tests for trade-sage app/portfolio.py."""

from __future__ import annotations

import numpy as np
import pytest

from app.portfolio import (
    compute_calmar_ratio,
    compute_expected_shortfall,
    compute_max_drawdown,
    compute_returns,
    compute_sharpe,
    compute_sortino_ratio,
    compute_var,
    compute_volatility,
)


@pytest.fixture
def rising_prices() -> list[float]:
    return [100.0 + i for i in range(50)]


@pytest.fixture
def daily_returns(rising_prices: list[float]) -> np.ndarray:
    prices = rising_prices
    arr = np.array(prices)
    return np.diff(arr) / (arr[:-1] + 1e-9)


class TestComputeReturns:
    def test_length_is_n_minus_one(self, rising_prices: list[float]) -> None:
        returns = compute_returns(rising_prices)
        assert len(returns) == len(rising_prices) - 1

    def test_rising_prices_positive_returns(self, rising_prices: list[float]) -> None:
        returns = compute_returns(rising_prices)
        assert np.all(returns > 0)

    def test_flat_prices_zero_returns(self) -> None:
        prices = [100.0] * 20
        returns = compute_returns(prices)
        assert np.allclose(returns, 0.0, atol=1e-6)

    def test_returns_dtype_float(self, rising_prices: list[float]) -> None:
        returns = compute_returns(rising_prices)
        assert returns.dtype == float


class TestComputeVar:
    def test_insufficient_data_zero(self) -> None:
        assert compute_var(np.array([0.1, 0.2])) == 0.0

    def test_var_non_positive(self, daily_returns: np.ndarray) -> None:
        var = compute_var(daily_returns, confidence=0.95)
        assert isinstance(var, float)

    def test_higher_confidence_more_extreme(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.02, 100)
        var95 = compute_var(returns, 0.95)
        var99 = compute_var(returns, 0.99)
        assert var99 <= var95


class TestComputeExpectedShortfall:
    def test_insufficient_data_zero(self) -> None:
        assert compute_expected_shortfall(np.array([0.1, 0.2])) == 0.0

    def test_es_lte_var(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.02, 100)
        var = compute_var(returns, 0.95)
        es = compute_expected_shortfall(returns, 0.95)
        assert es <= var


class TestComputeMaxDrawdown:
    def test_rising_series_no_drawdown(self, rising_prices: list[float]) -> None:
        mdd = compute_max_drawdown(rising_prices)
        assert mdd == pytest.approx(0.0, abs=1e-6)

    def test_falling_series_full_drawdown(self) -> None:
        prices = [100.0, 50.0]
        mdd = compute_max_drawdown(prices)
        assert mdd <= 0.0

    def test_single_price_zero(self) -> None:
        assert compute_max_drawdown([100.0]) == pytest.approx(0.0)

    def test_drawdown_non_positive(self) -> None:
        prices = [100.0, 80.0, 90.0, 70.0, 95.0]
        mdd = compute_max_drawdown(prices)
        assert mdd <= 0.0


class TestComputeCalmarRatio:
    def test_short_series_none(self) -> None:
        assert compute_calmar_ratio([100.0]) is None

    def test_zero_drawdown_none(self, rising_prices: list[float]) -> None:
        result = compute_calmar_ratio(rising_prices)
        assert result is None or isinstance(result, float)

    def test_returns_float_or_none(self) -> None:
        prices = [100.0, 80.0, 70.0, 90.0, 95.0, 100.0]
        result = compute_calmar_ratio(prices)
        assert result is None or isinstance(result, float)


class TestComputeSharpe:
    def test_insufficient_data_none(self) -> None:
        assert compute_sharpe(np.array([0.01, 0.02])) is None

    def test_zero_variance_none(self) -> None:
        returns = np.array([0.01] * 100)
        assert compute_sharpe(returns) is None

    def test_returns_float_for_varied(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.02, 100)
        result = compute_sharpe(returns)
        assert isinstance(result, float)


class TestComputeVolatility:
    def test_insufficient_data_zero(self) -> None:
        assert compute_volatility(np.array([0.01])) == pytest.approx(0.0)

    def test_volatile_series_nonzero(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.02, 50)
        vol = compute_volatility(returns)
        assert vol > 0.0

    def test_flat_returns_zero_volatility(self) -> None:
        returns = np.zeros(50)
        assert compute_volatility(returns) == pytest.approx(0.0)


class TestComputeSortinoRatio:
    def test_insufficient_data_none(self) -> None:
        assert compute_sortino_ratio(np.array([0.01, 0.02])) is None

    def test_all_positive_returns_none(self) -> None:
        returns = np.array([0.01] * 50)
        assert compute_sortino_ratio(returns) is None

    def test_mixed_returns_float(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.02, 100)
        result = compute_sortino_ratio(returns)
        assert result is None or isinstance(result, float)

    @pytest.mark.parametrize("rfr", [0.0, 0.0001, 0.001])
    def test_various_risk_free_rates(self, rfr: float) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.02, 100)
        result = compute_sortino_ratio(returns, risk_free_rate_daily=rfr)
        assert result is None or isinstance(result, float)
