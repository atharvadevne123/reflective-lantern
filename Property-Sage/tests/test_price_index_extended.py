"""Tests for get_stddev() in Property-Sage NeighborhoodPriceIndex."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.price_index import NeighborhoodPriceIndex


class TestGetStddev:
    def test_returns_none_for_missing_neighborhood(self) -> None:
        idx = NeighborhoodPriceIndex()
        assert idx.get_stddev("nowhere") is None

    def test_returns_none_for_single_sample(self) -> None:
        idx = NeighborhoodPriceIndex()
        idx.add_sample("A", 300_000.0)
        assert idx.get_stddev("A") is None

    def test_returns_stddev_for_two_samples(self) -> None:
        idx = NeighborhoodPriceIndex()
        idx.add_sample("B", 200_000.0)
        idx.add_sample("B", 400_000.0)
        result = idx.get_stddev("B")
        assert result is not None
        assert result == pytest.approx(141421.356, rel=1e-3)

    def test_stddev_positive(self) -> None:
        idx = NeighborhoodPriceIndex()
        for price in [100_000.0, 200_000.0, 150_000.0, 180_000.0]:
            idx.add_sample("C", price)
        assert idx.get_stddev("C") > 0
