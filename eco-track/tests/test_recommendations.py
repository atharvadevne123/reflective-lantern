"""Recommendation engine tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.recommendations import REDUCTION_ACTIONS, get_recommendations


@pytest.fixture()
def typical_activity():
    return {
        "transport_km": 50.0,
        "flight_hours": 3.0,
        "electricity_kwh": 300.0,
        "natural_gas_m3": 35.0,
        "meat_meals_per_week": 7.0,
        "dairy_servings_per_day": 2.0,
        "recycling_rate": 0.4,
    }


def test_get_recommendations_returns_list(typical_activity):
    recs = get_recommendations(typical_activity)
    assert isinstance(recs, list)


def test_get_recommendations_sorted_by_co2(typical_activity):
    recs = get_recommendations(typical_activity)
    savings = [r["co2_saving_kg"] for r in recs]
    assert savings == sorted(savings, reverse=True)


def test_get_recommendations_respects_max(typical_activity):
    recs = get_recommendations(typical_activity, max_recommendations=3)
    assert len(recs) <= 3


def test_get_recommendations_has_required_keys(typical_activity):
    recs = get_recommendations(typical_activity)
    for rec in recs:
        for key in ["action_id", "category", "description", "co2_saving_kg", "effort", "priority"]:
            assert key in rec


def test_get_recommendations_priority_sequential(typical_activity):
    recs = get_recommendations(typical_activity)
    priorities = [r["priority"] for r in recs]
    assert priorities == list(range(1, len(priorities) + 1))


def test_zero_emissions_no_flight_recommendation():
    activity = {
        "transport_km": 0.0,
        "flight_hours": 0.0,
        "electricity_kwh": 0.0,
        "natural_gas_m3": 0.0,
        "meat_meals_per_week": 0.0,
        "dairy_servings_per_day": 0.0,
        "recycling_rate": 1.0,
    }
    recs = get_recommendations(activity)
    action_ids = [r["action_id"] for r in recs]
    assert "reduce_flights" not in action_ids
    assert "switch_to_ev" not in action_ids


def test_high_carbon_activity_gets_many_recommendations():
    high_carbon = {
        "transport_km": 200.0,
        "flight_hours": 10.0,
        "electricity_kwh": 800.0,
        "natural_gas_m3": 100.0,
        "meat_meals_per_week": 14.0,
        "dairy_servings_per_day": 4.0,
        "recycling_rate": 0.1,
    }
    recs = get_recommendations(high_carbon, max_recommendations=10)
    assert len(recs) >= 5


def test_reduction_actions_all_have_co2_saving():
    for action_id, action in REDUCTION_ACTIONS.items():
        assert action["co2_saving_kg"] > 0, f"{action_id} has no CO2 saving"
