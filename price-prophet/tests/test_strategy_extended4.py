"""Extended trading strategy tests for Price-Prophet — batch 4."""
from __future__ import annotations

import pytest
import numpy as np


class TestTradingStrategyExtended:
    def test_buy_signal_on_oversold(self) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=25.0, macd_hist=-0.1, price_vs_ma=-0.05)
        assert result.get("signal") in ("BUY", "HOLD")

    def test_sell_signal_on_overbought(self) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=78.0, macd_hist=0.2, price_vs_ma=0.08)
        assert result.get("signal") in ("SELL", "HOLD")

    def test_hold_on_neutral(self) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=50.0, macd_hist=0.0, price_vs_ma=0.0)
        assert result.get("signal") == "HOLD"

    @pytest.mark.parametrize("rsi", [0.0, 30.0, 50.0, 70.0, 100.0])
    def test_valid_rsi_range_no_error(self, rsi: float) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=rsi, macd_hist=0.0, price_vs_ma=0.0)
        assert "signal" in result

    def test_confidence_range(self) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=55.0, macd_hist=0.1, price_vs_ma=0.02)
        confidence = result.get("confidence", 0.5)
        assert 0.0 <= confidence <= 1.0

    def test_returns_dict(self) -> None:
        try:
            from price_prophet.strategy import evaluate_signal
        except ImportError:
            pytest.skip("module not available")
        result = evaluate_signal(rsi=50.0, macd_hist=0.0, price_vs_ma=0.0)
        assert isinstance(result, dict)
