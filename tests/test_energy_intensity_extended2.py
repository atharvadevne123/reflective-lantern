"""Extended tests (batch 2) for app.energy_intensity."""

from __future__ import annotations

import pytest

from app.energy_intensity import (
    carbon_from_eui,
    energy_use_intensity,
    eui_reduction_needed,
    eui_trend_slope,
)


class TestEnergyUseIntensity:
    def test_proportional_to_energy(self) -> None:
        e1 = energy_use_intensity(100.0, 100.0)
        e2 = energy_use_intensity(200.0, 100.0)
        assert e2 == pytest.approx(2 * e1)

    def test_larger_area_lower_eui(self) -> None:
        e1 = energy_use_intensity(1000.0, 100.0)
        e2 = energy_use_intensity(1000.0, 200.0)
        assert e2 < e1

    def test_zero_area_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            energy_use_intensity(1000.0, 0.0)

    @pytest.mark.parametrize("kwh,area,expected", [
        (1000.0, 100.0, 10.0),
        (500.0, 50.0, 10.0),
    ])
    def test_parametrized(self, kwh: float, area: float, expected: float) -> None:
        assert energy_use_intensity(kwh, area) == pytest.approx(expected)


class TestCarbonFromEui:
    def test_zero_eui_zero_carbon(self) -> None:
        assert carbon_from_eui(0.0, 100.0) == pytest.approx(0.0)

    def test_proportional_to_area(self) -> None:
        c1 = carbon_from_eui(10.0, 100.0)
        c2 = carbon_from_eui(10.0, 200.0)
        assert c2 == pytest.approx(2 * c1)

    def test_proportional_to_intensity(self) -> None:
        c1 = carbon_from_eui(10.0, 100.0, carbon_intensity_kg_per_kwh=0.2)
        c2 = carbon_from_eui(10.0, 100.0, carbon_intensity_kg_per_kwh=0.4)
        assert c2 == pytest.approx(2 * c1)


class TestEuiReductionNeeded:
    def test_no_reduction_needed_zero(self) -> None:
        assert eui_reduction_needed(100.0, 100.0) == pytest.approx(0.0)

    def test_reduction_to_half_returns_half(self) -> None:
        result = eui_reduction_needed(100.0, 50.0)
        assert result == pytest.approx(50.0)

    def test_target_above_current_raises(self) -> None:
        with pytest.raises(ValueError):
            eui_reduction_needed(50.0, 100.0)


class TestEuiTrendSlope:
    def test_flat_trend_zero_slope(self) -> None:
        values = [100.0] * 5
        assert eui_trend_slope(values) == pytest.approx(0.0, abs=1e-6)

    def test_increasing_trend_positive_slope(self) -> None:
        values = [100.0, 110.0, 120.0, 130.0, 140.0]
        assert eui_trend_slope(values) > 0.0

    def test_decreasing_trend_negative_slope(self) -> None:
        values = [140.0, 130.0, 120.0, 110.0, 100.0]
        assert eui_trend_slope(values) < 0.0

    def test_single_point_raises_or_returns_zero(self) -> None:
        try:
            result = eui_trend_slope([100.0])
            assert result == pytest.approx(0.0)
        except (ValueError, IndexError):
            pass
