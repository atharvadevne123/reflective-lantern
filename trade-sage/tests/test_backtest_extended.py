"""Extended backtester tests for Trade-Sage — edge cases and parametrised scenarios."""

from __future__ import annotations

import numpy as np
import pytest

from app.backtest import compare_strategies, run_backtest, summarise_backtest


@pytest.fixture()
def rising_market() -> np.ndarray:
    return np.linspace(100.0, 150.0, 252)


@pytest.fixture()
def flat_market() -> np.ndarray:
    return np.full(252, 100.0)


@pytest.fixture()
def falling_market() -> np.ndarray:
    return np.linspace(150.0, 100.0, 252)


def test_run_backtest_always_long_positive_in_rising_market(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    assert result.total_return > 0.0


def test_run_backtest_always_flat_zero_return(flat_market):
    signals = np.ones(len(flat_market), dtype=int)
    result = run_backtest(flat_market, signals)
    assert result.total_return == pytest.approx(0.0, abs=0.05)


def test_run_backtest_raises_on_length_mismatch():
    prices = np.linspace(100, 200, 50)
    signals = np.ones(60, dtype=int)
    with pytest.raises(ValueError):
        run_backtest(prices, signals)


def test_run_backtest_too_short_returns_empty_result():
    result = run_backtest(np.array([100.0]), np.array([1]))
    assert result.total_return == 0.0
    assert result.n_trades == 0


def test_run_backtest_equity_curve_starts_at_one(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    assert result.equity_curve[0] == pytest.approx(1.0, abs=1e-6)


def test_run_backtest_max_drawdown_non_positive(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    assert result.max_drawdown <= 0.0


def test_run_backtest_win_rate_in_01_range(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    assert 0.0 <= result.win_rate <= 1.0


def test_run_backtest_cash_position_no_return(flat_market):
    signals = np.zeros(len(flat_market), dtype=int)
    result = run_backtest(flat_market, signals)
    assert result.total_return == pytest.approx(0.0, abs=0.001)


def test_summarise_backtest_contains_all_keys(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    summary = summarise_backtest(result)
    for key in [
        "total_return_pct",
        "annualised_return_pct",
        "max_drawdown_pct",
        "n_trades",
        "win_rate_pct",
    ]:
        assert key in summary


def test_summarise_backtest_equity_curve_length_matches(rising_market):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals)
    summary = summarise_backtest(result)
    assert summary["equity_curve_length"] == len(result.equity_curve)


def test_compare_strategies_returns_all_names(rising_market):
    strategies = {
        "always_long": np.ones(len(rising_market), dtype=int),
        "always_flat": np.zeros(len(rising_market), dtype=int),
    }
    comparison = compare_strategies(rising_market, strategies)
    assert set(comparison.keys()) == {"always_long", "always_flat"}


@pytest.mark.parametrize("transaction_cost", [0.0, 0.001, 0.005])
def test_run_backtest_different_transaction_costs(rising_market, transaction_cost: float):
    signals = np.ones(len(rising_market), dtype=int)
    result = run_backtest(rising_market, signals, transaction_cost=transaction_cost)
    assert isinstance(result.total_return, float)
