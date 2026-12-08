"""Extended tests for flexibility_potential in app.flexibility_score."""

from __future__ import annotations

import pytest

from app.flexibility_score import flexibility_potential


class TestFlexibilityPotential:
    def test_fully_flexible_returns_one(self) -> None:
        assert flexibility_potential(1000.0, 1000.0) == pytest.approx(1.0)

    def test_half_flexible_returns_half(self) -> None:
        assert flexibility_potential(500.0, 1000.0) == pytest.approx(0.5)

    def test_zero_shiftable_returns_zero(self) -> None:
        assert flexibility_potential(0.0, 1000.0) == pytest.approx(0.0)

    def test_above_total_clamped_to_one(self) -> None:
        assert flexibility_potential(1500.0, 1000.0) == pytest.approx(1.0)

    def test_negative_shiftable_raises(self) -> None:
        with pytest.raises(ValueError):
            flexibility_potential(-100.0, 1000.0)

    def test_zero_total_raises(self) -> None:
        with pytest.raises(ValueError):
            flexibility_potential(100.0, 0.0)

    def test_negative_total_raises(self) -> None:
        with pytest.raises(ValueError):
            flexibility_potential(100.0, -500.0)

    @pytest.mark.parametrize(
        "shiftable,total,expected",
        [
            (200.0, 1000.0, 0.2),
            (750.0, 1000.0, 0.75),
            (1000.0, 2000.0, 0.5),
        ],
    )
    def test_parametrized(
        self, shiftable: float, total: float, expected: float
    ) -> None:
        assert flexibility_potential(shiftable, total) == pytest.approx(
            expected, rel=1e-5
        )
