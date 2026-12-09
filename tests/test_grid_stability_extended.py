"""Extended tests for short_circuit_ratio in app.grid_stability."""

from __future__ import annotations

import pytest

from app.grid_stability import short_circuit_ratio


class TestShortCircuitRatio:
    def test_equal_values_returns_one(self) -> None:
        assert short_circuit_ratio(100.0, 100.0) == pytest.approx(1.0)

    def test_strong_grid_gives_high_scr(self) -> None:
        assert short_circuit_ratio(100.0, 1_000.0) == pytest.approx(10.0)

    def test_weak_grid_gives_low_scr(self) -> None:
        scr = short_circuit_ratio(500.0, 1_000.0)
        assert scr == pytest.approx(2.0)

    def test_zero_rated_mva_raises(self) -> None:
        with pytest.raises(ValueError):
            short_circuit_ratio(0.0, 500.0)

    def test_zero_sc_mva_raises(self) -> None:
        with pytest.raises(ValueError):
            short_circuit_ratio(100.0, 0.0)

    def test_negative_rated_mva_raises(self) -> None:
        with pytest.raises(ValueError):
            short_circuit_ratio(-10.0, 500.0)

    @pytest.mark.parametrize(
        "rated,sc,expected",
        [
            (50.0, 500.0, 10.0),
            (200.0, 400.0, 2.0),
            (100.0, 250.0, 2.5),
        ],
    )
    def test_parametrized(
        self, rated: float, sc: float, expected: float
    ) -> None:
        assert short_circuit_ratio(rated, sc) == pytest.approx(expected, rel=1e-4)
