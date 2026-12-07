"""Tests for compute_volatility() in trade-sage portfolio module."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.portfolio import compute_volatility


class TestComputeVolatility:
    def test_zero_std_returns_zero(self) -> None:
        returns = np.zeros(10)
        assert compute_volatility(returns) == pytest.approx(0.0)

    def test_fewer_than_two_returns_zero(self) -> None:
        assert compute_volatility(np.array([0.01])) == 0.0

    def test_empty_returns_zero(self) -> None:
        assert compute_volatility(np.array([])) == 0.0

    def test_positive_volatility(self) -> None:
        rng = np.random.default_rng(42)
        returns = rng.normal(0, 0.01, 252)
        vol = compute_volatility(returns)
        assert vol > 0

    def test_higher_std_higher_vol(self) -> None:
        rng = np.random.default_rng(0)
        low_vol = compute_volatility(rng.normal(0, 0.005, 252))
        high_vol = compute_volatility(rng.normal(0, 0.02, 252))
        assert high_vol > low_vol
