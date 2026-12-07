"""Third extended batch of tests for trade-sage backtesting utilities."""

from __future__ import annotations

import numpy as np
import pytest

from app.backtest import (
    BacktestResult,
    compare_strategies,
    run_backtest,
    summarise_backtest,
)


def _flat_prices(n: int = 100, start: float = 100.0) -> np.ndarray:
    return np.full(n, start, dtype=float)


def _rising_prices(n: int = 100) -> np.ndarray:
    return np.linspace(100.0, 200.0, n)


def _all_long(n: int = 100) -> np.ndarray:
    return np.ones(n, dtype=int)


def _all_flat(n: int = 100) -> np.ndarray:
    return np.zeros(n, dtype=int)


class TestRunBacktest:
    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            run_backtest(np.array([1.0, 2.0, 3.0]), np.array([1, 0]))

    def test_single_price_returns_zero(self):
        result = run_backtest(np.array([100.0]), np.array([1]))
        assert result.total_return == 0.0
        assert result.n_trades == 0

    def test_flat_prices_zero_return(self):
        prices = _flat_prices(50)
        signals = _all_long(50)
        result = run_backtest(prices, signals)
        assert result.total_return == pytest.approx(0.0, abs=1e-6)

    def test_rising_prices_all_long_positive_return(self):
        prices = _rising_prices(50)
        signals = _all_long(50)
        result = run_backtest(prices, signals)
        assert result.total_return > 0

    def test_all_flat_zero_trades(self):
        prices = _rising_prices(50)
        signals = _all_flat(50)
        result = run_backtest(prices, signals)
        assert result.n_trades == 0

    def test_max_drawdown_non_positive(self):
        prices = _rising_prices(50)
        signals = _all_long(50)
        result = run_backtest(prices, signals)
        assert result.max_drawdown <= 0.0

    def test_win_rate_in_0_1(self):
        prices = _rising_prices(50)
        signals = _all_long(50)
        result = run_backtest(prices, signals)
        assert 0.0 <= result.win_rate <= 1.0

    def test_equity_curve_starts_at_1(self):
        prices = _rising_prices(50)
        signals = _all_long(50)
        result = run_backtest(prices, signals)
        assert result.equity_curve[0] == pytest.approx(1.0)

    def test_equity_curve_length(self):
        n = 50
        prices = _rising_prices(n)
        signals = _all_long(n)
        result = run_backtest(prices, signals)
        assert len(result.equity_curve) == n

    def test_returns_backtest_result(self):
        prices = _rising_prices(20)
        signals = _all_long(20)
        result = run_backtest(prices, signals)
        assert isinstance(result, BacktestResult)


class TestSummariseBacktest:
    def _base_result(self) -> BacktestResult:
        return BacktestResult(
            total_return=0.1,
            annualised_return=0.12,
            max_drawdown=-0.05,
            sharpe_ratio=1.5,
            n_trades=10,
            win_rate=0.6,
        )

    def test_has_expected_keys(self):
        summary = summarise_backtest(self._base_result())
        expected = {
            "total_return_pct",
            "annualised_return_pct",
            "max_drawdown_pct",
            "sharpe_ratio",
            "n_trades",
            "win_rate_pct",
            "equity_curve_length",
        }
        assert set(summary.keys()) == expected

    def test_total_return_pct_scaled(self):
        result = BacktestResult(0.1, 0.0, 0.0, None, 0, 0.0)
        summary = summarise_backtest(result)
        assert summary["total_return_pct"] == pytest.approx(10.0)

    def test_sharpe_none_preserved(self):
        result = BacktestResult(0.0, 0.0, 0.0, None, 0, 0.0)
        summary = summarise_backtest(result)
        assert summary["sharpe_ratio"] is None

    def test_n_trades_int(self):
        summary = summarise_backtest(self._base_result())
        assert isinstance(summary["n_trades"], int)


class TestCompareStrategies:
    def test_all_strategies_in_result(self):
        prices = _rising_prices(50)
        strategies = {
            "long": _all_long(50),
            "flat": _all_flat(50),
        }
        result = compare_strategies(prices, strategies)
        assert set(result.keys()) == {"long", "flat"}

    def test_empty_strategies(self):
        prices = _rising_prices(50)
        result = compare_strategies(prices, {})
        assert result == {}

    def test_each_summary_has_keys(self):
        prices = _rising_prices(30)
        strategies = {"s1": _all_long(30)}
        result = compare_strategies(prices, strategies)
        assert "total_return_pct" in result["s1"]
