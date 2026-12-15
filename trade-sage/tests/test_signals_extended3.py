"""Further extended trading signal tests for Trade-Sage."""

from __future__ import annotations

import pytest

from app.signals import SignalStrength, TradingSignal, classify_signal


@pytest.mark.parametrize(
    "confidence,expected_strength",
    [
        (0.80, SignalStrength.STRONG),
        (0.75, SignalStrength.STRONG),
        (0.70, SignalStrength.MODERATE),
        (0.60, SignalStrength.MODERATE),
        (0.55, SignalStrength.WEAK),
        (0.40, SignalStrength.WEAK),
    ],
)
def test_classify_signal_strength_thresholds(confidence, expected_strength):
    signal = classify_signal(1, confidence, horizon_days=5)
    assert signal.strength == expected_strength


def test_classify_signal_buy_direction():
    signal = classify_signal(1, 0.80, horizon_days=5)
    assert signal.direction == "BUY"


def test_classify_signal_sell_direction():
    signal = classify_signal(0, 0.80, horizon_days=5)
    assert signal.direction == "SELL"


def test_classify_signal_confidence_rounded():
    signal = classify_signal(1, 0.756789, horizon_days=5)
    assert signal.confidence == pytest.approx(0.7568, abs=1e-4)


def test_classify_signal_horizon_preserved():
    signal = classify_signal(1, 0.80, horizon_days=10)
    assert signal.horizon_days == 10


def test_trading_signal_is_actionable_strong():
    signal = TradingSignal(
        direction="BUY", confidence=0.80, strength=SignalStrength.STRONG, horizon_days=5
    )
    assert signal.is_actionable is True


def test_trading_signal_is_actionable_moderate():
    signal = TradingSignal(
        direction="SELL", confidence=0.65, strength=SignalStrength.MODERATE, horizon_days=5
    )
    assert signal.is_actionable is True


def test_trading_signal_not_actionable_weak():
    signal = TradingSignal(
        direction="BUY", confidence=0.50, strength=SignalStrength.WEAK, horizon_days=5
    )
    assert signal.is_actionable is False


def test_signal_strength_enum_values():
    assert str(SignalStrength.STRONG) == "STRONG"
    assert str(SignalStrength.MODERATE) == "MODERATE"
    assert str(SignalStrength.WEAK) == "WEAK"


def test_classify_signal_returns_trading_signal():
    signal = classify_signal(1, 0.80, horizon_days=5)
    assert isinstance(signal, TradingSignal)


@pytest.mark.parametrize("horizon", [1, 5, 10, 20])
def test_classify_signal_various_horizons(horizon):
    signal = classify_signal(1, 0.75, horizon_days=horizon)
    assert signal.horizon_days == horizon


def test_classify_signal_confidence_at_exact_boundary_strong():
    signal = classify_signal(1, 0.75, horizon_days=5)
    assert signal.strength == SignalStrength.STRONG


def test_classify_signal_confidence_at_exact_boundary_moderate():
    signal = classify_signal(1, 0.60, horizon_days=5)
    assert signal.strength == SignalStrength.MODERATE


def test_trading_signal_direction_is_string():
    signal = classify_signal(1, 0.80, horizon_days=5)
    assert isinstance(signal.direction, str)
