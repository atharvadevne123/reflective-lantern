"""Extended tests for app.renewable_curtailment – curtailment_index, curtailed_energy, revenue_lost."""

from __future__ import annotations

import pytest

from app.renewable_curtailment import (
    curtailment_index,
    curtailment_rate,
    curtailed_energy,
    revenue_lost,
)


class TestCurtailmentIndex:
    def test_full_curtailment_returns_one(self) -> None:
        assert curtailment_index(1000.0, 1000.0) == pytest.approx(1.0)

    def test_no_curtailment_returns_zero(self) -> None:
        assert curtailment_index(0.0, 1000.0) == pytest.approx(0.0)

    def test_half_curtailment(self) -> None:
        assert curtailment_index(500.0, 1000.0) == pytest.approx(0.5)

    def test_above_available_clamped(self) -> None:
        assert curtailment_index(1500.0, 1000.0) == pytest.approx(1.0)

    def test_negative_curtailed_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailment_index(-100.0, 1000.0)

    def test_zero_available_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailment_index(100.0, 0.0)

    @pytest.mark.parametrize(
        "curtailed,available,expected",
        [
            (200.0, 1000.0, 0.2),
            (750.0, 1500.0, 0.5),
            (100.0, 400.0, 0.25),
        ],
    )
    def test_parametrized(self, curtailed: float, available: float, expected: float) -> None:
        assert curtailment_index(curtailed, available) == pytest.approx(expected, rel=1e-5)


class TestCurtailedEnergy:
    def test_fully_dispatched_zero_curtailment(self) -> None:
        assert curtailed_energy(100.0, 100.0, 1.0) == pytest.approx(0.0)

    def test_zero_dispatched_full_curtailment(self) -> None:
        assert curtailed_energy(100.0, 0.0, 1.0) == pytest.approx(100.0)

    def test_half_dispatched(self) -> None:
        assert curtailed_energy(100.0, 50.0, 2.0) == pytest.approx(100.0)

    def test_negative_available_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailed_energy(-10.0, 50.0, 1.0)

    def test_zero_duration_raises(self) -> None:
        with pytest.raises(ValueError):
            curtailed_energy(100.0, 50.0, 0.0)

    def test_dispatched_exceeds_available_clamped(self) -> None:
        # Function should return 0 when dispatched > available (no curtailment)
        result = curtailed_energy(80.0, 100.0, 1.0)
        assert result == pytest.approx(0.0)


class TestRevenueLost:
    def test_zero_curtailment_zero_revenue(self) -> None:
        assert revenue_lost(0.0, 0.10) == pytest.approx(0.0)

    def test_basic_calculation(self) -> None:
        assert revenue_lost(100.0, 0.10) == pytest.approx(10.0)

    def test_negative_curtailed_raises(self) -> None:
        with pytest.raises(ValueError):
            revenue_lost(-10.0, 0.10)

    def test_negative_price_raises(self) -> None:
        with pytest.raises(ValueError):
            revenue_lost(100.0, -0.10)

    @pytest.mark.parametrize("price", [0.05, 0.10, 0.25])
    def test_proportional_to_price(self, price: float) -> None:
        result = revenue_lost(1000.0, price)
        assert result == pytest.approx(1000.0 * price)
