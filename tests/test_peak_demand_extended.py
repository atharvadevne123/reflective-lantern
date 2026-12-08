"""Extended tests for demand_diversity_factor in app.peak_demand."""

from __future__ import annotations

import pytest

from app.peak_demand import demand_diversity_factor


class TestDemandDiversityFactor:
    def test_fully_coincident_returns_one(self) -> None:
        assert demand_diversity_factor([50.0, 50.0], 100.0) == pytest.approx(1.0)

    def test_non_coincident_above_one(self) -> None:
        result = demand_diversity_factor([100.0, 100.0], 150.0)
        assert result > 1.0

    def test_single_load_returns_one(self) -> None:
        assert demand_diversity_factor([75.0], 75.0) == pytest.approx(1.0)

    def test_zero_coincident_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([100.0, 50.0], 0.0)

    def test_empty_list_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([], 100.0)

    def test_negative_coincident_raises(self) -> None:
        with pytest.raises(ValueError):
            demand_diversity_factor([100.0], -10.0)

    @pytest.mark.parametrize(
        "peaks,coincident,expected",
        [
            ([100.0, 80.0, 60.0], 200.0, 240.0 / 200.0),
            ([50.0, 50.0, 50.0], 100.0, 150.0 / 100.0),
            ([200.0], 200.0, 1.0),
        ],
    )
    def test_parametrized(
        self, peaks: list[float], coincident: float, expected: float
    ) -> None:
        assert demand_diversity_factor(peaks, coincident) == pytest.approx(
            expected, rel=1e-5
        )
