"""Extended tests for trade-sage trading signal classification and aggregation."""

from __future__ import annotations

import pytest

from app.signals import (
    SignalStrength,
    TradingSignal,
    aggregate_signals,
    classify_signal,
)

# ---------------------------------------------------------------------------
# classify_signal — direction
# ---------------------------------------------------------------------------


def test_classify_signal_buy():
    sig = classify_signal(1, 0.80, 5)
    assert sig.direction == "BUY"


def test_classify_signal_sell():
    sig = classify_signal(0, 0.80, 5)
    assert sig.direction == "SELL"


# ---------------------------------------------------------------------------
# classify_signal — strength
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "confidence,expected_strength",
    [
        (0.76, SignalStrength.STRONG),
        (0.75, SignalStrength.STRONG),
        (0.70, SignalStrength.MODERATE),
        (0.60, SignalStrength.MODERATE),
        (0.59, SignalStrength.WEAK),
        (0.0, SignalStrength.WEAK),
    ],
)
def test_classify_signal_strength_thresholds(confidence, expected_strength):
    sig = classify_signal(1, confidence, 3)
    assert sig.strength == expected_strength


# ---------------------------------------------------------------------------
# TradingSignal.is_actionable
# ---------------------------------------------------------------------------


def test_is_actionable_strong():
    sig = TradingSignal("BUY", 0.80, SignalStrength.STRONG, 5)
    assert sig.is_actionable is True


def test_is_actionable_moderate():
    sig = TradingSignal("SELL", 0.65, SignalStrength.MODERATE, 3)
    assert sig.is_actionable is True


def test_is_actionable_weak():
    sig = TradingSignal("BUY", 0.50, SignalStrength.WEAK, 1)
    assert sig.is_actionable is False


# ---------------------------------------------------------------------------
# aggregate_signals
# ---------------------------------------------------------------------------


def test_aggregate_signals_buy_majority():
    signals = [
        classify_signal(1, 0.80, 5),
        classify_signal(1, 0.75, 5),
        classify_signal(0, 0.65, 5),
    ]
    result = aggregate_signals(signals)
    assert result["consensus"] == "BUY"
    assert result["buy_votes"] == 2
    assert result["sell_votes"] == 1


def test_aggregate_signals_sell_majority():
    signals = [
        classify_signal(0, 0.80, 5),
        classify_signal(0, 0.70, 5),
        classify_signal(1, 0.55, 5),
    ]
    result = aggregate_signals(signals)
    assert result["consensus"] == "SELL"


def test_aggregate_signals_neutral():
    signals = [
        classify_signal(1, 0.75, 5),
        classify_signal(0, 0.75, 5),
    ]
    result = aggregate_signals(signals)
    assert result["consensus"] == "NEUTRAL"


def test_aggregate_signals_mean_confidence():
    signals = [
        TradingSignal("BUY", 0.80, SignalStrength.STRONG, 5),
        TradingSignal("SELL", 0.60, SignalStrength.MODERATE, 5),
    ]
    result = aggregate_signals(signals)
    assert result["mean_confidence"] == pytest.approx(0.70, rel=1e-3)


def test_aggregate_signals_empty_raises():
    with pytest.raises(ValueError):
        aggregate_signals([])


def test_aggregate_signals_single():
    sig = classify_signal(1, 0.90, 10)
    result = aggregate_signals([sig])
    assert result["consensus"] == "BUY"
    assert result["buy_votes"] == 1


def test_aggregate_signals_returns_keys():
    result = aggregate_signals([classify_signal(1, 0.70, 5)])
    for k in ("buy_votes", "sell_votes", "consensus", "mean_confidence"):
        assert k in result
