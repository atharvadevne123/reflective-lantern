"""Extended tests for fleet-mind app/fuel_efficiency.py (batch 2)."""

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
)


class TestLitresPer100kmExtended:
    def test_zero_distance_returns_zero(self) -> None:
        assert litres_per_100km(0.0, 50.0) == pytest.approx(0.0)

    def test_negative_distance_returns_zero(self) -> None:
        assert litres_per_100km(-100.0, 50.0) == pytest.approx(0.0)

    def test_simple_calculation(self) -> None:
        assert litres_per_100km(100.0, 8.0) == pytest.approx(8.0)

    def test_long_distance(self) -> None:
        assert litres_per_100km(500.0, 40.0) == pytest.approx(8.0)

    def test_zero_fuel(self) -> None:
        assert litres_per_100km(100.0, 0.0) == pytest.approx(0.0)


class TestKmPerLitreExtended:
    def test_zero_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, -10.0) == pytest.approx(0.0)

    def test_simple_calculation(self) -> None:
        assert km_per_litre(100.0, 10.0) == pytest.approx(10.0)

    def test_zero_distance(self) -> None:
        assert km_per_litre(0.0, 10.0) == pytest.approx(0.0)


class TestEfficiencyScoreExtended:
    def test_at_baseline_gives_one(self) -> None:
        assert efficiency_score(10.0, baseline=10.0) == pytest.approx(1.0)

    def test_below_baseline_gives_above_one_clamped(self) -> None:
        assert efficiency_score(5.0, baseline=10.0) == pytest.approx(1.0)

    def test_double_baseline_gives_zero(self) -> None:
        assert efficiency_score(20.0, baseline=10.0) == pytest.approx(0.0)

    def test_very_high_consumption_clamped_at_zero(self) -> None:
        assert efficiency_score(100.0, baseline=10.0) == pytest.approx(0.0)

    def test_zero_baseline_returns_zero(self) -> None:
        assert efficiency_score(10.0, baseline=0.0) == pytest.approx(0.0)


class TestLoadAdjustedConsumptionExtended:
    def test_zero_load_returns_base(self) -> None:
        assert load_adjusted_consumption(8.0, 0.0) == pytest.approx(8.0)

    def test_load_increases_consumption(self) -> None:
        result = load_adjusted_consumption(8.0, 1000.0, factor=0.002)
        assert result > 8.0

    def test_exact_calculation(self) -> None:
        result = load_adjusted_consumption(10.0, 500.0, factor=0.002)
        assert result == pytest.approx(20.0)


class TestFleetAverageEfficiencyExtended:
    def test_empty_returns_zero(self) -> None:
        assert fleet_average_efficiency([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        m = FuelMetrics("V1", 100.0, 8.0)
        assert fleet_average_efficiency([m]) == pytest.approx(8.0)

    def test_fleet_weighted_average(self) -> None:
        m1 = FuelMetrics("V1", 100.0, 8.0)
        m2 = FuelMetrics("V2", 200.0, 20.0)
        result = fleet_average_efficiency([m1, m2])
        assert result == pytest.approx(28.0 / 300.0 * 100.0)

    def test_zero_distance_vehicles_handled(self) -> None:
        m = FuelMetrics("V1", 0.0, 10.0)
        assert fleet_average_efficiency([m]) == pytest.approx(0.0)


class TestCo2KgFromLitresExtended:
    def test_zero_fuel_zero_emissions(self) -> None:
        assert co2_kg_from_litres(0.0) == pytest.approx(0.0)

    def test_default_factor(self) -> None:
        assert co2_kg_from_litres(10.0) == pytest.approx(23.1)

    def test_custom_factor(self) -> None:
        assert co2_kg_from_litres(10.0, emission_factor=2.68) == pytest.approx(26.8)

    def test_proportional(self) -> None:
        single = co2_kg_from_litres(1.0)
        double = co2_kg_from_litres(2.0)
        assert double == pytest.approx(2.0 * single)
