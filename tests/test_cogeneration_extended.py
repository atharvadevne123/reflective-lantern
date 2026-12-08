"""Extended tests for chp_utilization_factor in app.cogeneration."""

from __future__ import annotations

import pytest

from app.cogeneration import chp_utilization_factor


class TestChpUtilizationFactor:
    def test_full_year_operation_returns_one(self) -> None:
        assert chp_utilization_factor(8760.0) == pytest.approx(1.0)

    def test_half_year_operation_returns_half(self) -> None:
        assert chp_utilization_factor(4380.0) == pytest.approx(0.5)

    def test_zero_hours_returns_zero(self) -> None:
        assert chp_utilization_factor(0.0) == pytest.approx(0.0)

    def test_above_max_clamped_to_one(self) -> None:
        assert chp_utilization_factor(10_000.0) == pytest.approx(1.0)

    def test_negative_operating_hours_raises(self) -> None:
        with pytest.raises(ValueError):
            chp_utilization_factor(-100.0)

    def test_zero_max_hours_raises(self) -> None:
        with pytest.raises(ValueError):
            chp_utilization_factor(100.0, 0.0)

    @pytest.mark.parametrize(
        "actual,maximum,expected",
        [
            (6_000.0, 8760.0, 6_000.0 / 8760.0),
            (3_500.0, 7_000.0, 0.5),
            (1_000.0, 2_000.0, 0.5),
        ],
    )
    def test_parametrized(
        self, actual: float, maximum: float, expected: float
    ) -> None:
        assert chp_utilization_factor(actual, maximum) == pytest.approx(
            expected, rel=1e-5
        )
