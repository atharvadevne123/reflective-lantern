"""Extended tests for trade-sage trading signals module."""

from __future__ import annotations

import pytest

from app.signals import (
    SignalStrength,
    TradingSignal,
    aggregate_signals,
    classify_signal,
)


class TestSignalStrengthEnum:
    def test_all_values_exist(self):
        names = {s.name for s in SignalStrength}
        assert names == {"STRONG", "MODERATE", "WEAK"}

    def test_values_are_strings(self):
        for s in SignalStrength:
            assert isinstance(s.value, str)


class TestTradingSignal:
    def test_is_actionable_strong(self):
        sig = TradingSignal("BUY", 0.9, SignalStrength.STRONG, 5)
        assert sig.is_actionable is True

    def test_is_actionable_moderate(self):
        sig = TradingSignal("SELL", 0.65, SignalStrength.MODERATE, 5)
        assert sig.is_actionable is True

    def test_is_actionable_weak_false(self):
        sig = TradingSignal("BUY", 0.5, SignalStrength.WEAK, 5)
        assert sig.is_actionable is False


class TestClassifySignal:
    def test_prediction_1_gives_buy(self):
        sig = classify_signal(1, 0.8, 5)
        assert sig.direction == "BUY"

    def test_prediction_0_gives_sell(self):
        sig = classify_signal(0, 0.8, 5)
        assert sig.direction == "SELL"

    def test_confidence_075_is_strong(self):
        sig = classify_signal(1, 0.75, 5)
        assert sig.strength == SignalStrength.STRONG

    def test_confidence_09_is_strong(self):
        sig = classify_signal(1, 0.90, 5)
        assert sig.strength == SignalStrength.STRONG

    def test_confidence_060_is_moderate(self):
        sig = classify_signal(1, 0.60, 5)
        assert sig.strength == SignalStrength.MODERATE

    def test_confidence_070_is_moderate(self):
        sig = classify_signal(1, 0.70, 5)
        assert sig.strength == SignalStrength.MODERATE

    def test_confidence_below_060_is_weak(self):
        sig = classify_signal(1, 0.55, 5)
        assert sig.strength == SignalStrength.WEAK

    def test_horizon_days_stored(self):
        sig = classify_signal(1, 0.8, 10)
        assert sig.horizon_days == 10

    def test_confidence_rounded(self):
        sig = classify_signal(1, 0.123456789, 5)
        assert sig.confidence == pytest.approx(0.1235, abs=1e-4)

    @pytest.mark.parametrize("pred,direction", [(1, "BUY"), (0, "SELL")])
    def test_directions(self, pred, direction):
        sig = classify_signal(pred, 0.8, 5)
        assert sig.direction == direction

    @pytest.mark.parametrize(
        "conf,strength",
        [
            (0.80, SignalStrength.STRONG),
            (0.65, SignalStrength.MODERATE),
            (0.50, SignalStrength.WEAK),
        ],
    )
    def test_strength_buckets(self, conf, strength):
        sig = classify_signal(1, conf, 5)
        assert sig.strength == strength


class TestAggregateSignals:
    def test_empty_raises(self):
        with pytest.raises(ValueError):
            aggregate_signals([])

    def test_all_buy_consensus(self):
        signals = [classify_signal(1, 0.8, 5) for _ in range(3)]
        result = aggregate_signals(signals)
        assert result["consensus"] == "BUY"

    def test_all_sell_consensus(self):
        signals = [classify_signal(0, 0.8, 5) for _ in range(3)]
        result = aggregate_signals(signals)
        assert result["consensus"] == "SELL"

    def test_tie_is_neutral(self):
        signals = [classify_signal(1, 0.8, 5), classify_signal(0, 0.8, 5)]
        result = aggregate_signals(signals)
        assert result["consensus"] == "NEUTRAL"

    def test_buy_votes_count(self):
        signals = [classify_signal(1, 0.8, 5)] * 2 + [classify_signal(0, 0.8, 5)]
        result = aggregate_signals(signals)
        assert result["buy_votes"] == 2
        assert result["sell_votes"] == 1

    def test_mean_confidence_computed(self):
        s1 = TradingSignal("BUY", 0.8, SignalStrength.STRONG, 5)
        s2 = TradingSignal("BUY", 0.6, SignalStrength.MODERATE, 5)
        result = aggregate_signals([s1, s2])
        assert result["mean_confidence"] == pytest.approx(0.7, abs=1e-4)

    def test_has_all_keys(self):
        signals = [classify_signal(1, 0.8, 5)]
        result = aggregate_signals(signals)
        assert set(result.keys()) == {"buy_votes", "sell_votes", "consensus", "mean_confidence"}

    def test_single_buy_signal(self):
        signals = [classify_signal(1, 0.9, 5)]
        result = aggregate_signals(signals)
        assert result["buy_votes"] == 1
        assert result["sell_votes"] == 0
        assert result["consensus"] == "BUY"
