"""Tests for mpg_to_l_per_100km() in fleet-mind fuel_efficiency module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.fuel_efficiency import mpg_to_l_per_100km


class TestMpgToLPer100Km:
    def test_30_mpg(self) -> None:
        result = mpg_to_l_per_100km(30.0)
        assert result == pytest.approx(9.416, rel=1e-3)

    def test_56_mpg(self) -> None:
        result = mpg_to_l_per_100km(56.0)
        assert result == pytest.approx(5.044, rel=1e-3)

    def test_zero_mpg_returns_zero(self) -> None:
        assert mpg_to_l_per_100km(0.0) == 0.0

    def test_negative_mpg_returns_zero(self) -> None:
        assert mpg_to_l_per_100km(-10.0) == 0.0

    def test_higher_mpg_lower_consumption(self) -> None:
        assert mpg_to_l_per_100km(60.0) < mpg_to_l_per_100km(40.0)
