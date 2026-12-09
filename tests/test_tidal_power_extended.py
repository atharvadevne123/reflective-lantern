"""Extended tests for tidal_capacity_factor in app.tidal_power."""

from __future__ import annotations

import pytest

from app.tidal_power import tidal_capacity_factor


class TestTidalCapacityFactor:
    def test_full_utilisation_returns_one(self) -> None:
        assert tidal_capacity_factor(8760.0, 1.0) == pytest.approx(1.0)

    def test_half_utilisation_returns_half(self) -> None:
        assert tidal_capacity_factor(4380.0, 1.0) == pytest.approx(0.5)

    def test_zero_actual_kwh_returns_zero(self) -> None:
        assert tidal_capacity_factor(0.0, 500.0) == pytest.approx(0.0)

    def test_zero_rated_kw_returns_zero(self) -> None:
        assert tidal_capacity_factor(100.0, 0.0) == pytest.approx(0.0)

    def test_above_max_clamped(self) -> None:
        assert tidal_capacity_factor(10_000.0, 1.0) == pytest.approx(1.0)

    def test_negative_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            tidal_capacity_factor(-100.0, 500.0)

    @pytest.mark.parametrize(
        "actual,rated,hours,expected",
        [
            (1_000_000.0, 200.0, 8760.0, 1_000_000.0 / (200.0 * 8760.0)),
            (500_000.0, 100.0, 8760.0, min(1.0, 500_000.0 / (100.0 * 8760.0))),
        ],
    )
    def test_parametrized(
        self, actual: float, rated: float, hours: float, expected: float
    ) -> None:
        assert tidal_capacity_factor(actual, rated, hours) == pytest.approx(
            expected, rel=1e-4
        )
