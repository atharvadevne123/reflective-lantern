"""Tests for the energy efficiency recommendation engine."""

from __future__ import annotations

import pytest

from app.recommendation import (
    Recommendation,
    RecommendationCategory,
    RecommendationEngine,
    RecommendationPriority,
    generate_recommendations,
)

# ---------------------------------------------------------------------------
# Recommendation dataclass
# ---------------------------------------------------------------------------


def test_recommendation_payback_computed() -> None:
    rec = Recommendation(
        id="test",
        category=RecommendationCategory.SOLAR,
        priority=RecommendationPriority.MEDIUM,
        title="Test",
        description="desc",
        estimated_upfront_cost=1000.0,
        estimated_annual_savings_currency=200.0,
    )
    assert rec.payback_years == 5.0


def test_recommendation_no_payback_zero_cost() -> None:
    rec = Recommendation(
        id="behav",
        category=RecommendationCategory.BEHAVIOUR,
        priority=RecommendationPriority.LOW,
        title="Behaviour change",
        description="desc",
        estimated_upfront_cost=0.0,
        estimated_annual_savings_currency=100.0,
    )
    assert rec.payback_years is None


def test_recommendation_to_dict_keys() -> None:
    rec = Recommendation(
        id="x",
        category=RecommendationCategory.HVAC,
        priority=RecommendationPriority.HIGH,
        title="Replace HVAC",
        description="desc",
    )
    d = rec.to_dict()
    expected = {
        "id",
        "category",
        "priority",
        "title",
        "description",
        "estimated_annual_savings_kwh",
        "estimated_annual_savings_currency",
        "estimated_upfront_cost",
        "payback_years",
        "confidence",
    }
    assert set(d.keys()) == expected


def test_recommendation_to_dict_enum_values() -> None:
    rec = Recommendation(
        id="led",
        category=RecommendationCategory.LIGHTING,
        priority=RecommendationPriority.MEDIUM,
        title="LED upgrade",
        description="desc",
    )
    d = rec.to_dict()
    assert d["category"] == "lighting"
    assert d["priority"] == "medium"


# ---------------------------------------------------------------------------
# RecommendationEngine.analyse
# ---------------------------------------------------------------------------


@pytest.fixture()
def engine() -> RecommendationEngine:
    return RecommendationEngine(tariff_rate=0.15)


def test_engine_no_smart_meter(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, has_smart_meter=False)
    ids = [r.id for r in recs]
    assert "install_smart_meter" in ids


def test_engine_has_smart_meter_no_meter_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, has_smart_meter=True)
    ids = [r.id for r in recs]
    assert "install_smart_meter" not in ids


def test_engine_led_low_pct(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, lighting_pct_led=20.0)
    ids = [r.id for r in recs]
    assert "upgrade_to_led" in ids


def test_engine_led_already_done(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, lighting_pct_led=100.0)
    ids = [r.id for r in recs]
    assert "upgrade_to_led" not in ids


def test_engine_aged_hvac(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, hvac_age_years=20)
    ids = [r.id for r in recs]
    assert "replace_aged_hvac" in ids


def test_engine_new_hvac_no_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, hvac_age_years=5)
    ids = [r.id for r in recs]
    assert "replace_aged_hvac" not in ids


def test_engine_solar_recommendation_high_eui(engine) -> None:
    recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=100.0, has_solar=False)
    ids = [r.id for r in recs]
    assert "install_solar_pv" in ids


def test_engine_no_solar_rec_when_already_installed(engine) -> None:
    recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=100.0, has_solar=True)
    ids = [r.id for r in recs]
    assert "install_solar_pv" not in ids


def test_engine_battery_rec_with_solar(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, has_solar=True, has_battery=False)
    ids = [r.id for r in recs]
    assert "add_battery_storage" in ids


def test_engine_no_battery_rec_when_already_installed(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, has_solar=True, has_battery=True)
    ids = [r.id for r in recs]
    assert "add_battery_storage" not in ids


def test_engine_high_peak_demand_battery(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, peak_demand_kw=100.0)
    ids = [r.id for r in recs]
    assert "peak_demand_battery" in ids


def test_engine_low_peak_demand_no_battery_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, peak_demand_kw=10.0)
    ids = [r.id for r in recs]
    assert "peak_demand_battery" not in ids


def test_engine_high_temperature_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, avg_indoor_temp_c=24.0)
    ids = [r.id for r in recs]
    assert "lower_thermostat" in ids


def test_engine_normal_temperature_no_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, avg_indoor_temp_c=20.0)
    ids = [r.id for r in recs]
    assert "lower_thermostat" not in ids


def test_engine_very_high_eui_audit_rec(engine) -> None:
    recs = engine.analyse(annual_kwh=100000.0, floor_area_m2=200.0)
    ids = [r.id for r in recs]
    assert "energy_audit" in ids


def test_engine_sorted_high_before_low(engine) -> None:
    recs = engine.analyse(
        annual_kwh=5000.0,
        floor_area_m2=100.0,
        has_smart_meter=False,
        lighting_pct_led=20.0,
        avg_indoor_temp_c=24.0,
    )
    priorities = [r.priority for r in recs]
    priority_vals = [{"high": 0, "medium": 1, "low": 2}[p.value] for p in priorities]
    assert priority_vals == sorted(priority_vals)


def test_engine_empty_profile_no_crash(engine) -> None:
    recs = engine.analyse(annual_kwh=0.0, floor_area_m2=100.0)
    assert isinstance(recs, list)


# ---------------------------------------------------------------------------
# generate_recommendations wrapper
# ---------------------------------------------------------------------------


def test_generate_recommendations_returns_dicts() -> None:
    result = generate_recommendations(annual_kwh=5000.0, floor_area_m2=100.0)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, dict)
        assert "id" in item
        assert "priority" in item


@pytest.mark.parametrize(
    "annual_kwh,floor_area_m2",
    [
        (1000.0, 50.0),
        (10000.0, 200.0),
        (50000.0, 500.0),
    ],
)
def test_generate_recommendations_various_profiles(annual_kwh, floor_area_m2) -> None:
    result = generate_recommendations(annual_kwh=annual_kwh, floor_area_m2=floor_area_m2)
    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_recommendation_to_dict_has_expected_keys() -> None:
    rec = Recommendation(
        id="test",
        category=RecommendationCategory.LIGHTING,
        priority=RecommendationPriority.HIGH,
        title="Test",
        description="Test description",
        estimated_annual_savings_kwh=100.0,
    )
    d = rec.to_dict()
    assert "id" in d
    assert "category" in d
    assert "priority" in d


def test_generate_recommendations_no_smart_meter_includes_smart_meter_rec() -> None:
    recs = generate_recommendations(
        annual_kwh=5000.0,
        floor_area_m2=100.0,
        has_smart_meter=False,
    )
    ids = [r["id"] for r in recs]
    assert "install_smart_meter" in ids


def test_generate_recommendations_has_smart_meter_no_smart_meter_rec() -> None:
    recs = generate_recommendations(
        annual_kwh=5000.0,
        floor_area_m2=100.0,
        has_smart_meter=True,
    )
    ids = [r["id"] for r in recs]
    assert "install_smart_meter" not in ids


def test_recommendation_engine_returns_list() -> None:
    engine = RecommendationEngine()
    recs = engine.analyse(annual_kwh=10000.0, floor_area_m2=200.0)
    assert isinstance(recs, list)
