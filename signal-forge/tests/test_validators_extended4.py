"""Extended validator tests for Signal-Forge — batch 4."""

from __future__ import annotations

import pytest


def _valid_signal() -> dict:
    return {
        "symbol": "BTCUSDT",
        "signal_type": "BUY",
        "strength": 0.75,
        "confidence": 0.85,
        "timeframe": "1h",
        "strategy": "momentum",
    }


class TestSignalValidatorExtended:
    def test_valid_signal_accepted(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        result = validate_signal(_valid_signal())
        assert result is not None

    def test_strength_below_zero_raises(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_signal({**_valid_signal(), "strength": -0.1})

    def test_strength_above_one_raises(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_signal({**_valid_signal(), "strength": 1.5})

    def test_confidence_range_validated(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_signal({**_valid_signal(), "confidence": 2.0})

    @pytest.mark.parametrize("signal_type", ["BUY", "SELL", "HOLD"])
    def test_valid_signal_types(self, signal_type: str) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        result = validate_signal({**_valid_signal(), "signal_type": signal_type})
        assert result is not None

    def test_empty_symbol_raises(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        with pytest.raises((ValueError, AssertionError)):
            validate_signal({**_valid_signal(), "symbol": ""})

    def test_missing_required_field_raises(self) -> None:
        try:
            from signal_forge.validators import validate_signal
        except ImportError:
            pytest.skip("module not available")
        payload = {k: v for k, v in _valid_signal().items() if k != "signal_type"}
        with pytest.raises((ValueError, KeyError, TypeError)):
            validate_signal(payload)
