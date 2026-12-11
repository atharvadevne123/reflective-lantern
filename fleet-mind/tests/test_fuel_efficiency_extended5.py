"""Extended tests for fleet-mind app/fuel_efficiency.py (batch 5)."""

from __future__ import annotations

import pytest

from app.fuel_efficiency import (
    FuelMetrics,
    co2_kg_from_litres,
    efficiency_score,
    fleet_average_efficiency,
    km_per_litre,
    litres_per_100km,
    load_adjusted_consumption,
    mpg_to_l_per_100km,
)


class TestLitresPer100km:
    def test_zero_distance_returns_zero(self) -> None:
        assert litres_per_100km(0.0, 10.0) == pytest.approx(0.0)

    def test_negative_distance_returns_zero(self) -> None:
        assert litres_per_100km(-100.0, 10.0) == pytest.approx(0.0)

    def test_correct_calculation(self) -> None:
        assert litres_per_100km(100.0, 10.0) == pytest.approx(10.0)

    def test_half_distance_doubles_rate(self) -> None:
        assert litres_per_100km(50.0, 10.0) == pytest.approx(20.0)

    @pytest.mark.parametrize(
        "dist,fuel,expected",
        [
            (100.0, 10.0, 10.0),
            (200.0, 10.0, 5.0),
            (50.0, 5.0, 10.0),
        ],
    )
    def test_parametrised(self, dist: float, fuel: float, expected: float) -> None:
        assert litres_per_100km(dist, fuel) == pytest.approx(expected)


class TestKmPerLitre:
    def test_zero_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, -1.0) == pytest.approx(0.0)

    def test_correct_calculation(self) -> None:
        assert km_per_litre(100.0, 10.0) == pytest.approx(10.0)

    def test_zero_distance(self) -> None:
        assert km_per_litre(0.0, 10.0) == pytest.approx(0.0)


class TestEfficiencyScore:
    def test_at_baseline_midpoint(self) -> None:
        assert efficiency_score(10.0, baseline=10.0) == pytest.approx(1.0)

    def test_above_baseline_low_score(self) -> None:
        score = efficiency_score(20.0, baseline=10.0)
        assert score <= 0.0

    def test_zero_baseline_returns_zero(self) -> None:
        assert efficiency_score(10.0, baseline=0.0) == pytest.approx(0.0)

    def test_very_efficient_clamped_to_one(self) -> None:
        assert efficiency_score(0.0, baseline=10.0) == pytest.approx(1.0)

    def test_score_in_range(self) -> None:
        score = efficiency_score(8.0, baseline=10.0)
        assert 0.0 <= score <= 1.0


class TestLoadAdjustedConsumption:
    def test_zero_load_unchanged(self) -> None:
        assert load_adjusted_consumption(10.0, 0.0) == pytest.approx(10.0)

    def test_load_increases_consumption(self) -> None:
        adj = load_adjusted_consumption(10.0, 1000.0, factor=0.002)
        assert adj > 10.0

    def test_known_calculation(self) -> None:
        adj = load_adjusted_consumption(10.0, 500.0, factor=0.002)
        assert adj == pytest.approx(10.0 * (1 + 0.002 * 500.0))


class TestFleetAverageEfficiency:
    def test_empty_list_zero(self) -> None:
        assert fleet_average_efficiency([]) == pytest.approx(0.0)

    def test_zero_distance_zero(self) -> None:
        metrics = [FuelMetrics("v1", 0.0, 10.0)]
        assert fleet_average_efficiency(metrics) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        metrics = [FuelMetrics("v1", 100.0, 10.0)]
        assert fleet_average_efficiency(metrics) == pytest.approx(10.0)

    def test_weighted_average(self) -> None:
        metrics = [
            FuelMetrics("v1", 100.0, 10.0),
            FuelMetrics("v2", 200.0, 10.0),
        ]
        result = fleet_average_efficiency(metrics)
        assert result == pytest.approx(20.0 / 300.0 * 100.0)


class TestMpgToLPer100km:
    def test_zero_mpg_returns_zero(self) -> None:
        assert mpg_to_l_per_100km(0.0) == pytest.approx(0.0)

    def test_negative_mpg_returns_zero(self) -> None:
        assert mpg_to_l_per_100km(-10.0) == pytest.approx(0.0)

    def test_known_conversion(self) -> None:
        result = mpg_to_l_per_100km(28.248)
        assert result == pytest.approx(10.0, rel=0.01)


class TestCo2KgFromLitres:
    def test_zero_fuel_zero_co2(self) -> None:
        assert co2_kg_from_litres(0.0) == pytest.approx(0.0)

    def test_default_emission_factor(self) -> None:
        assert co2_kg_from_litres(10.0) == pytest.approx(23.1)

    def test_custom_emission_factor(self) -> None:
        assert co2_kg_from_litres(10.0, emission_factor=2.0) == pytest.approx(20.0)

    @pytest.mark.parametrize(
        "litres,factor,expected",
        [
            (5.0, 2.31, 11.55),
            (100.0, 2.31, 231.0),
        ],
    )
    def test_parametrised_co2(self, litres: float, factor: float, expected: float) -> None:
        assert co2_kg_from_litres(litres, factor) == pytest.approx(expected)
