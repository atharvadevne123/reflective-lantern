"""Extended risk management tests for Trade-Sage — batch 2."""
from __future__ import annotations

import pytest
import numpy as np


class TestPositionSizingExtended:
    def test_zero_risk_returns_zero_size(self) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        size = calculate_position_size(
            account_balance=10_000,
            risk_pct=0.0,
            entry_price=100.0,
            stop_loss_price=95.0,
        )
        assert size == 0

    def test_position_size_scales_with_balance(self) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        size_small = calculate_position_size(10_000, 0.02, 100.0, 95.0)
        size_large = calculate_position_size(100_000, 0.02, 100.0, 95.0)
        assert size_large > size_small

    def test_tighter_stop_increases_position(self) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        wide_stop = calculate_position_size(10_000, 0.02, 100.0, 50.0)
        tight_stop = calculate_position_size(10_000, 0.02, 100.0, 99.0)
        assert tight_stop > wide_stop

    def test_returns_non_negative(self) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        size = calculate_position_size(10_000, 0.01, 100.0, 95.0)
        assert size >= 0

    @pytest.mark.parametrize("risk_pct", [0.005, 0.01, 0.02, 0.05])
    def test_various_risk_percentages(self, risk_pct: float) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        size = calculate_position_size(10_000, risk_pct, 100.0, 95.0)
        assert size >= 0

    def test_returns_numeric(self) -> None:
        try:
            from trade_sage.risk_management import calculate_position_size
        except ImportError:
            pytest.skip("module not available")
        size = calculate_position_size(10_000, 0.02, 100.0, 95.0)
        assert isinstance(size, (int, float))
