"""Extended tests for eui_trend_slope in app.energy_intensity."""

from __future__ import annotations

import pytest

from app.energy_intensity import eui_trend_slope


class TestEuiTrendSlope:
    def test_flat_trend_returns_zero(self) -> None:
        assert eui_trend_slope([100.0, 100.0, 100.0]) == pytest.approx(0.0)

    def test_improving_trend_negative_slope(self) -> None:
        result = eui_trend_slope([200.0, 180.0, 160.0])
        assert result < 0.0

    def test_worsening_trend_positive_slope(self) -> None:
        result = eui_trend_slope([100.0, 120.0, 140.0])
        assert result > 0.0

    def test_two_point_slope(self) -> None:
        result = eui_trend_slope([100.0, 110.0])
        assert result == pytest.approx(10.0)

    def test_single_value_raises(self) -> None:
        with pytest.raises(ValueError):
            eui_trend_slope([100.0])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            eui_trend_slope([])

    def test_linear_decreasing(self) -> None:
        values = [200.0, 190.0, 180.0, 170.0, 160.0]
        result = eui_trend_slope(values)
        assert result == pytest.approx(-10.0, rel=1e-5)

    @pytest.mark.parametrize(
        "values,expected",
        [
            ([100.0, 102.0], 2.0),
            ([150.0, 150.0, 150.0], 0.0),
            ([90.0, 80.0, 70.0], -10.0),
        ],
    )
    def test_parametrized(self, values: list[float], expected: float) -> None:
        assert eui_trend_slope(values) == pytest.approx(expected, rel=1e-5)
