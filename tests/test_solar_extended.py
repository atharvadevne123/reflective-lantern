"""Extended tests for degradation_adjusted_output_kwh and other solar functions."""

from __future__ import annotations

import pytest

from app.solar import (
    capacity_factor,
    degradation_adjusted_output_kwh,
    generation_kwh,
    panel_efficiency_ratio,
    self_consumption,
)


class TestDegradationAdjustedOutputKwh:
    def test_year_one_returns_first_year_kwh(self) -> None:
        assert degradation_adjusted_output_kwh(10_000.0, 1) == 10_000.0

    def test_year_two_applies_one_degradation_step(self) -> None:
        result = degradation_adjusted_output_kwh(10_000.0, 2, 0.005)
        assert result == pytest.approx(9_950.0, rel=1e-4)

    def test_year_ten_compounded(self) -> None:
        result = degradation_adjusted_output_kwh(10_000.0, 10, 0.005)
        expected = 10_000.0 * (0.995**9)
        assert result == pytest.approx(expected, rel=1e-4)

    @pytest.mark.parametrize(
        "kwh,year,rate,expected",
        [
            (5_000.0, 1, 0.01, 5_000.0),
            (5_000.0, 2, 0.01, 4_950.0),
            (5_000.0, 3, 0.02, 5_000.0 * 0.98**2),
            (0.0, 5, 0.005, 0.0),
        ],
    )
    def test_parametrized(
        self,
        kwh: float,
        year: int,
        rate: float,
        expected: float,
    ) -> None:
        assert degradation_adjusted_output_kwh(kwh, year, rate) == pytest.approx(expected, rel=1e-4)

    def test_negative_kwh_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(-1.0, 1)

    def test_year_zero_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(1000.0, 0)

    def test_invalid_degradation_rate_raises(self) -> None:
        with pytest.raises(ValueError):
            degradation_adjusted_output_kwh(1000.0, 1, 1.5)

    def test_zero_degradation_rate_no_loss(self) -> None:
        assert degradation_adjusted_output_kwh(8_000.0, 25, 0.0) == pytest.approx(8_000.0, rel=1e-6)


class TestGenerationKwh:
    def test_positive_irradiance_produces_output(self) -> None:
        assert generation_kwh(5.0, 10.0, 0.20) > 0

    def test_zero_irradiance_returns_zero(self) -> None:
        assert generation_kwh(0.0, 10.0, 0.20) == pytest.approx(0.0)

    def test_negative_irradiance_raises(self) -> None:
        with pytest.raises(ValueError):
            generation_kwh(-1.0, 10.0, 0.20)

    @pytest.mark.parametrize(
        "irradiance,area,efficiency,expected",
        [
            (5.0, 10.0, 0.20, 10.0),
            (4.0, 20.0, 0.15, 12.0),
        ],
    )
    def test_known_values(
        self, irradiance: float, area: float, efficiency: float, expected: float
    ) -> None:
        assert generation_kwh(irradiance, area, efficiency) == pytest.approx(expected, rel=1e-4)


class TestCapacityFactor:
    def test_full_capacity_gives_one(self) -> None:
        assert capacity_factor(8760.0, 1.0, 8760.0) == pytest.approx(1.0)

    def test_zero_actual_gives_zero(self) -> None:
        assert capacity_factor(0.0, 10.0, 8760.0) == pytest.approx(0.0)

    def test_zero_installed_gives_zero(self) -> None:
        assert capacity_factor(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_actual_raises(self) -> None:
        with pytest.raises(ValueError):
            capacity_factor(-1.0, 10.0)


class TestPanelEfficiencyRatio:
    def test_perfect_match_returns_one(self) -> None:
        assert panel_efficiency_ratio(100.0, 100.0) == pytest.approx(1.0)

    def test_zero_rated_returns_zero(self) -> None:
        assert panel_efficiency_ratio(50.0, 0.0) == pytest.approx(0.0)

    def test_actual_above_rated_capped_at_one(self) -> None:
        assert panel_efficiency_ratio(120.0, 100.0) == pytest.approx(1.0)


class TestSelfConsumption:
    def test_zero_generation_returns_zero(self) -> None:
        assert self_consumption(generation_kwh=0.0, consumption_kwh=500.0) == pytest.approx(0.0)

    def test_generation_covers_full_consumption(self) -> None:
        assert self_consumption(generation_kwh=1000.0, consumption_kwh=500.0) == pytest.approx(500.0)

    def test_generation_less_than_consumption(self) -> None:
        assert self_consumption(generation_kwh=200.0, consumption_kwh=500.0) == pytest.approx(200.0)
