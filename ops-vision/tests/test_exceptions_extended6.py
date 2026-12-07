"""Tests for PredictionTimeoutError in ops-vision exceptions module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.exceptions import OpsVisionError, PredictionTimeoutError


class TestPredictionTimeoutError:
    def test_is_ops_vision_error(self) -> None:
        err = PredictionTimeoutError(5.0)
        assert isinstance(err, OpsVisionError)

    def test_message_includes_timeout(self) -> None:
        err = PredictionTimeoutError(2.5)
        assert "2.5" in str(err)

    def test_timeout_seconds_attribute(self) -> None:
        err = PredictionTimeoutError(10.0)
        assert err.timeout_seconds == 10.0

    def test_repr_contains_class_name(self) -> None:
        err = PredictionTimeoutError(1.0)
        assert "PredictionTimeoutError" in repr(err)
