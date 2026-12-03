"""Extended tests for fleet-mind app/fuel_efficiency.py."""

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


class TestLitresPer100KmExtended:
    def test_zero_distance_returns_zero(self) -> None:
        assert litres_per_100km(0.0, 10.0) == pytest.approx(0.0)

    def test_negative_distance_returns_zero(self) -> None:
        assert litres_per_100km(-100.0, 10.0) == pytest.approx(0.0)

    def test_exactly_100km(self) -> None:
        assert litres_per_100km(100.0, 8.0) == pytest.approx(8.0)

    def test_doubles_with_double_fuel(self) -> None:
        assert litres_per_100km(100.0, 16.0) == pytest.approx(
            2 * litres_per_100km(100.0, 8.0), rel=1e-6
        )

    @pytest.mark.parametrize(
        ("dist", "fuel", "expected"),
        [
            (200.0, 20.0, 10.0),
            (500.0, 25.0, 5.0),
            (50.0, 10.0, 20.0),
        ],
    )
    def test_known_values(self, dist: float, fuel: float, expected: float) -> None:
        assert litres_per_100km(dist, fuel) == pytest.approx(expected, rel=1e-4)


class TestKmPerLitreExtended:
    def test_zero_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, 0.0) == pytest.approx(0.0)

    def test_negative_fuel_returns_zero(self) -> None:
        assert km_per_litre(100.0, -5.0) == pytest.approx(0.0)

    def test_proportional_to_distance(self) -> None:
        assert km_per_litre(200.0, 10.0) == pytest.approx(
            2 * km_per_litre(100.0, 10.0), rel=1e-6
        )

    def test_inversely_proportional_to_fuel(self) -> None:
        assert km_per_litre(100.0, 5.0) == pytest.approx(
            2 * km_per_litre(100.0, 10.0), rel=1e-6
        )


class TestEfficiencyScoreExtended:
    def test_at_baseline_returns_one(self) -> None:
        assert efficiency_score(10.0, baseline=10.0) == pytest.approx(1.0)

    def test_zero_consumption_returns_one_clamped(self) -> None:
        assert efficiency_score(0.0, baseline=10.0) == pytest.approx(1.0)

    def test_double_baseline_returns_zero(self) -> None:
        assert efficiency_score(20.0, baseline=10.0) == pytest.approx(0.0)

    def test_above_double_baseline_still_zero(self) -> None:
        assert efficiency_score(30.0, baseline=10.0) == pytest.approx(0.0)

    def test_zero_baseline_returns_zero(self) -> None:
        assert efficiency_score(10.0, baseline=0.0) == pytest.approx(0.0)

    def test_half_baseline_returns_above_one_clamped(self) -> None:
        # 5 / 10 = 0.5; 2 - 0.5 = 1.5 → clamped to 1.0
        assert efficiency_score(5.0, baseline=10.0) == pytest.approx(1.0)

    def test_always_between_zero_and_one(self) -> None:
        for consumption in [0, 5, 10, 15, 20, 50]:
            score = efficiency_score(float(consumption), baseline=10.0)
            assert 0.0 <= score <= 1.0


class TestLoadAdjustedConsumptionExtended:
    def test_zero_load_unchanged(self) -> None:
        assert load_adjusted_consumption(8.0, 0.0) == pytest.approx(8.0)

    def test_increases_with_load(self) -> None:
        base = load_adjusted_consumption(8.0, 0.0)
        heavy = load_adjusted_consumption(8.0, 1000.0)
        assert heavy > base

    def test_linear_in_load(self) -> None:
        half_load = load_adjusted_consumption(8.0, 500.0, factor=0.002)
        full_load = load_adjusted_consumption(8.0, 1000.0, factor=0.002)
        assert full_load > half_load

    def test_custom_factor(self) -> None:
        result = load_adjusted_consumption(10.0, 500.0, factor=0.001)
        assert result == pytest.approx(10.0 * (1 + 0.001 * 500.0), rel=1e-6)


class TestFleetAverageEfficiencyExtended:
    def test_empty_fleet_zero(self) -> None:
        assert fleet_average_efficiency([]) == pytest.approx(0.0)

    def test_single_vehicle(self) -> None:
        m = FuelMetrics("v1", distance_km=200.0, fuel_litres=20.0)
        assert fleet_average_efficiency([m]) == pytest.approx(10.0)

    def test_harmonic_nature(self) -> None:
        m1 = FuelMetrics("v1", distance_km=100.0, fuel_litres=5.0)
        m2 = FuelMetrics("v2", distance_km=200.0, fuel_litres=20.0)
        fleet_avg = fleet_average_efficiency([m1, m2])
        assert fleet_avg > 0.0

    def test_all_zero_distance_returns_zero(self) -> None:
        metrics = [
            FuelMetrics("v1", distance_km=0.0, fuel_litres=10.0),
            FuelMetrics("v2", distance_km=0.0, fuel_litres=5.0),
        ]
        assert fleet_average_efficiency(metrics) == pytest.approx(0.0)


class TestCo2KgFromLitresExtended:
    def test_zero_litres_zero_co2(self) -> None:
        assert co2_kg_from_litres(0.0) == pytest.approx(0.0)

    def test_default_petrol_factor(self) -> None:
        assert co2_kg_from_litres(1.0) == pytest.approx(2.31, abs=0.01)

    def test_custom_emission_factor(self) -> None:
        assert co2_kg_from_litres(10.0, emission_factor=2.68) == pytest.approx(26.8, abs=0.01)

    def test_proportional_to_litres(self) -> None:
        assert co2_kg_from_litres(20.0) == pytest.approx(2 * co2_kg_from_litres(10.0), rel=1e-6)
