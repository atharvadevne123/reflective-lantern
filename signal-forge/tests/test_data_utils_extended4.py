"""Tests for compute_rsi() in signal-forge data_utils."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.data_utils import compute_rsi


class TestComputeRsi:
    def test_output_length_matches_input(self) -> None:
        prices = pd.Series(range(1, 31), dtype=float)
        rsi = compute_rsi(prices, period=14)
        assert len(rsi) == len(prices)

    def test_rsi_bounded_0_100(self) -> None:
        prices = pd.Series(
            [10, 12, 11, 13, 14, 12, 15, 16, 14, 17, 18, 16, 19, 20, 18], dtype=float
        )
        rsi = compute_rsi(prices, period=14)
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_all_rising_rsi_above_50(self) -> None:
        prices = pd.Series([float(i) for i in range(1, 31)], dtype=float)
        rsi = compute_rsi(prices, period=5)
        valid = rsi.dropna()
        assert (valid > 50).all()

    def test_all_falling_rsi_below_50(self) -> None:
        prices = pd.Series([float(30 - i) for i in range(30)], dtype=float)
        rsi = compute_rsi(prices, period=5)
        valid = rsi.dropna()
        assert (valid < 50).all()

    def test_returns_series(self) -> None:
        prices = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0])
        result = compute_rsi(prices, period=3)
        assert isinstance(result, pd.Series)
