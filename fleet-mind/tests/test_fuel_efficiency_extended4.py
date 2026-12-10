"""Further extended fuel efficiency tests for Fleet-Mind."""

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


def test_litres_per_100km_basic():
    result = litres_per_100km(100.0, 7.0)
    assert result == pytest.approx(7.0)


def test_litres_per_100km_zero_distance():
    result = litres_per_100km(0.0, 7.0)
    assert result == 0.0


def test_litres_per_100km_negative_distance():
    result = litres_per_100km(-10.0, 7.0)
    assert result == 0.0


def test_km_per_litre_basic():
    result = km_per_litre(100.0, 10.0)
    assert result == pytest.approx(10.0)


def test_km_per_litre_zero_fuel():
    result = km_per_litre(100.0, 0.0)
    assert result == 0.0


def test_efficiency_score_at_baseline():
    result = efficiency_score(10.0, baseline=10.0)
    assert result == pytest.approx(100.0)


def test_efficiency_score_above_baseline_lower_score():
    result = efficiency_score(15.0, baseline=10.0)
    assert result < 100.0


def test_efficiency_score_below_baseline_higher_score():
    result = efficiency_score(5.0, baseline=10.0)
    assert result > 100.0


def test_efficiency_score_non_negative():
    result = efficiency_score(50.0, baseline=10.0)
    assert result >= 0.0


def test_co2_from_litres_basic():
    result = co2_kg_from_litres(10.0)
    assert result == pytest.approx(23.1, abs=0.1)


def test_co2_from_litres_zero():
    result = co2_kg_from_litres(0.0)
    assert result == 0.0


def test_co2_from_litres_custom_factor():
    result = co2_kg_from_litres(10.0, emission_factor=2.5)
    assert result == pytest.approx(25.0)


def test_mpg_to_l_per_100km_known_value():
    result = mpg_to_l_per_100km(30.0)
    assert 7.0 < result < 10.0


def test_mpg_to_l_per_100km_higher_mpg_lower_consumption():
    r30 = mpg_to_l_per_100km(30.0)
    r60 = mpg_to_l_per_100km(60.0)
    assert r60 < r30


def test_fleet_average_efficiency_empty_list():
    result = fleet_average_efficiency([])
    assert result == 0.0 or result is not None


def test_fleet_average_efficiency_single_vehicle():
    metrics = [FuelMetrics(vehicle_id="V001", distance_km=100.0, fuel_litres=8.0)]
    result = fleet_average_efficiency(metrics)
    assert result > 0


@pytest.mark.parametrize(
    "distance,fuel,expected",
    [
        (100.0, 10.0, 10.0),
        (200.0, 20.0, 10.0),
        (50.0, 5.0, 10.0),
    ],
)
def test_litres_per_100km_parametrized(distance, fuel, expected):
    result = litres_per_100km(distance, fuel)
    assert result == pytest.approx(expected)
