"""Second extended tests for fleet-mind fuel efficiency calculations."""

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


class TestLitresPer100km:
    def test_basic_calculation(self):
        result = litres_per_100km(100.0, 10.0)
        assert result == pytest.approx(10.0)

    def test_zero_distance_returns_zero(self):
        assert litres_per_100km(0.0, 10.0) == 0.0

    def test_negative_distance_returns_zero(self):
        assert litres_per_100km(-10.0, 5.0) == 0.0

    def test_long_distance(self):
        result = litres_per_100km(500.0, 40.0)
        assert result == pytest.approx(8.0)

    @pytest.mark.parametrize(
        "dist,fuel,expected",
        [
            (100.0, 10.0, 10.0),
            (200.0, 16.0, 8.0),
            (50.0, 5.0, 10.0),
        ],
    )
    def test_various_values(self, dist, fuel, expected):
        assert litres_per_100km(dist, fuel) == pytest.approx(expected)


class TestKmPerLitre:
    def test_basic_calculation(self):
        result = km_per_litre(100.0, 10.0)
        assert result == pytest.approx(10.0)

    def test_zero_fuel_returns_zero(self):
        assert km_per_litre(100.0, 0.0) == 0.0

    def test_negative_fuel_returns_zero(self):
        assert km_per_litre(100.0, -1.0) == 0.0

    def test_proportional(self):
        r1 = km_per_litre(100.0, 10.0)
        r2 = km_per_litre(200.0, 10.0)
        assert r2 == pytest.approx(2 * r1)


class TestEfficiencyScore:
    def test_at_baseline_gives_1(self):
        assert efficiency_score(10.0, baseline=10.0) == pytest.approx(1.0)

    def test_half_baseline_gives_1(self):
        result = efficiency_score(5.0, baseline=10.0)
        assert result == pytest.approx(1.0)

    def test_zero_score_at_double_baseline(self):
        result = efficiency_score(20.0, baseline=10.0)
        assert result == pytest.approx(0.0)

    def test_clamped_below_zero(self):
        result = efficiency_score(100.0, baseline=10.0)
        assert result == 0.0

    def test_clamped_above_one(self):
        result = efficiency_score(1.0, baseline=10.0)
        assert result == 1.0

    def test_zero_baseline_returns_zero(self):
        result = efficiency_score(10.0, baseline=0.0)
        assert result == 0.0

    def test_returns_float(self):
        assert isinstance(efficiency_score(8.0), float)


class TestLoadAdjustedConsumption:
    def test_zero_load_unchanged(self):
        result = load_adjusted_consumption(10.0, 0.0)
        assert result == pytest.approx(10.0)

    def test_load_increases_consumption(self):
        result = load_adjusted_consumption(10.0, 500.0)
        assert result > 10.0

    def test_custom_factor(self):
        result = load_adjusted_consumption(10.0, 100.0, factor=0.001)
        assert result == pytest.approx(10.0 * 1.1)

    def test_proportional_to_base(self):
        r1 = load_adjusted_consumption(10.0, 200.0)
        r2 = load_adjusted_consumption(20.0, 200.0)
        assert r2 == pytest.approx(2 * r1)


class TestFleetAverageEfficiency:
    def test_single_vehicle(self):
        metrics = [FuelMetrics("v1", 100.0, 10.0)]
        result = fleet_average_efficiency(metrics)
        assert result == pytest.approx(10.0)

    def test_multiple_vehicles_weighted(self):
        metrics = [
            FuelMetrics("v1", 100.0, 8.0),
            FuelMetrics("v2", 200.0, 20.0),
        ]
        result = fleet_average_efficiency(metrics)
        assert result == pytest.approx((28.0 / 300.0) * 100.0)

    def test_zero_distance_returns_zero(self):
        metrics = [FuelMetrics("v1", 0.0, 10.0)]
        result = fleet_average_efficiency(metrics)
        assert result == 0.0

    def test_empty_list_returns_zero(self):
        result = fleet_average_efficiency([])
        assert result == 0.0


class TestCo2KgFromLitres:
    def test_default_emission_factor(self):
        result = co2_kg_from_litres(10.0)
        assert result == pytest.approx(23.1)

    def test_custom_factor(self):
        result = co2_kg_from_litres(10.0, emission_factor=2.0)
        assert result == pytest.approx(20.0)

    def test_zero_fuel(self):
        assert co2_kg_from_litres(0.0) == 0.0

    def test_proportional(self):
        r1 = co2_kg_from_litres(5.0)
        r2 = co2_kg_from_litres(10.0)
        assert r2 == pytest.approx(2 * r1)
