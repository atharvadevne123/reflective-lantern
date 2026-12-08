"""Extended tests for frequency_reserve_requirement in app.grid_balancing."""

from __future__ import annotations

import pytest

from app.grid_balancing import frequency_reserve_requirement


class TestFrequencyReserveRequirement:
    def test_pct_reserve_dominates(self) -> None:
        result = frequency_reserve_requirement(1000.0, 100.0, 20.0)
        assert result == pytest.approx(200.0)

    def test_largest_infeed_dominates(self) -> None:
        result = frequency_reserve_requirement(1000.0, 300.0, 20.0)
        assert result == pytest.approx(300.0)

    def test_equal_returns_either(self) -> None:
        result = frequency_reserve_requirement(1000.0, 200.0, 20.0)
        assert result == pytest.approx(200.0)

    def test_zero_generation_raises(self) -> None:
        with pytest.raises(ValueError):
            frequency_reserve_requirement(0.0, 100.0)

    def test_zero_infeed_raises(self) -> None:
        with pytest.raises(ValueError):
            frequency_reserve_requirement(1000.0, 0.0)

    def test_reserve_above_100_raises(self) -> None:
        with pytest.raises(ValueError):
            frequency_reserve_requirement(1000.0, 100.0, 101.0)

    def test_zero_pct_returns_infeed(self) -> None:
        result = frequency_reserve_requirement(1000.0, 150.0, 0.0)
        assert result == pytest.approx(150.0)

    @pytest.mark.parametrize(
        "gen,infeed,pct,expected",
        [
            (500.0, 50.0, 20.0, 100.0),
            (500.0, 200.0, 10.0, 200.0),
            (2000.0, 300.0, 15.0, 300.0),
        ],
    )
    def test_parametrized(
        self, gen: float, infeed: float, pct: float, expected: float
    ) -> None:
        assert frequency_reserve_requirement(gen, infeed, pct) == pytest.approx(
            expected, rel=1e-5
        )
