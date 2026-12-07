"""Tests for trend_direction() in temporal-pulse forecaster module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.forecaster import trend_direction


class TestTrendDirection:
    def test_rising_series(self) -> None:
        series = [float(i) for i in range(1, 21)]
        assert trend_direction(series) == "rising"

    def test_falling_series(self) -> None:
        series = [float(20 - i) for i in range(20)]
        assert trend_direction(series) == "falling"

    def test_flat_series(self) -> None:
        series = [5.0] * 20
        assert trend_direction(series) == "flat"

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError):
            trend_direction([1.0])

    def test_two_elements_rising(self) -> None:
        assert trend_direction([1.0, 2.0]) == "rising"
