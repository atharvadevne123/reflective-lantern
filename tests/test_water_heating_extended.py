"""Extended tests for solar_fraction in app.water_heating."""

from __future__ import annotations

import pytest

from app.water_heating import solar_fraction


class TestSolarFraction:
    def test_full_solar_coverage_returns_one(self) -> None:
        assert solar_fraction(1000.0, 1000.0) == pytest.approx(1.0)

    def test_half_coverage_returns_half(self) -> None:
        assert solar_fraction(500.0, 1000.0) == pytest.approx(0.5)

    def test_zero_solar_returns_zero(self) -> None:
        assert solar_fraction(0.0, 1000.0) == pytest.approx(0.0)

    def test_over_demand_clamped_to_one(self) -> None:
        assert solar_fraction(1200.0, 1000.0) == pytest.approx(1.0)

    def test_negative_solar_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(-100.0, 1000.0)

    def test_zero_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(100.0, 0.0)

    def test_negative_demand_raises(self) -> None:
        with pytest.raises(ValueError):
            solar_fraction(100.0, -500.0)

    @pytest.mark.parametrize(
        "solar,total,expected",
        [
            (300.0, 1000.0, 0.3),
            (600.0, 2000.0, 0.3),
            (750.0, 1500.0, 0.5),
        ],
    )
    def test_parametrized(
        self, solar: float, total: float, expected: float
    ) -> None:
        assert solar_fraction(solar, total) == pytest.approx(expected, rel=1e-5)
