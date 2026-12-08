"""Extended tests for charging_efficiency_pct in app.ev_charging."""

from __future__ import annotations

import pytest

from app.ev_charging import charging_efficiency_pct


class TestChargingEfficiencyPct:
    def test_perfect_efficiency_returns_100(self) -> None:
        assert charging_efficiency_pct(10.0, 10.0) == pytest.approx(100.0)

    def test_typical_90_pct_efficiency(self) -> None:
        assert charging_efficiency_pct(9.0, 10.0) == pytest.approx(90.0)

    def test_zero_delivered_returns_zero(self) -> None:
        assert charging_efficiency_pct(0.0, 10.0) == pytest.approx(0.0)

    def test_over_100_clamped(self) -> None:
        assert charging_efficiency_pct(11.0, 10.0) == pytest.approx(100.0)

    def test_negative_delivered_raises(self) -> None:
        with pytest.raises(ValueError):
            charging_efficiency_pct(-1.0, 10.0)

    def test_zero_drawn_raises(self) -> None:
        with pytest.raises(ValueError):
            charging_efficiency_pct(5.0, 0.0)

    def test_negative_drawn_raises(self) -> None:
        with pytest.raises(ValueError):
            charging_efficiency_pct(5.0, -5.0)

    @pytest.mark.parametrize(
        "delivered,drawn,expected",
        [
            (8.0, 10.0, 80.0),
            (7.5, 10.0, 75.0),
            (9.5, 10.0, 95.0),
            (5.0, 5.0, 100.0),
        ],
    )
    def test_parametrized(
        self, delivered: float, drawn: float, expected: float
    ) -> None:
        assert charging_efficiency_pct(delivered, drawn) == pytest.approx(
            expected, rel=1e-4
        )
