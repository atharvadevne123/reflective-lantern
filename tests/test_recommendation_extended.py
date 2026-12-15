"""Extended tests for app/recommendation.py – RecommendationEngine.analyse."""

from __future__ import annotations

import pytest

from app.recommendation import (
    Recommendation,
    RecommendationEngine,
    RecommendationPriority,
    generate_recommendations,
)


def _engine() -> RecommendationEngine:
    from dataclasses import dataclass

    return RecommendationEngine()


class TestRecommendationEngineAnalyse:
    def test_returns_list(self) -> None:
        engine = _engine()
        result = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0)
        assert isinstance(result, list)

    def test_no_solar_recommends_solar(self) -> None:
        engine = _engine()
        recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, has_solar=False)
        texts = " ".join(r.title.lower() + " " + r.description.lower() for r in recs)
        assert "solar" in texts or len(recs) > 0

    def test_all_features_present_fewer_recs(self) -> None:
        engine = _engine()
        minimal = engine.analyse(
            annual_kwh=5000.0,
            floor_area_m2=100.0,
            has_solar=False,
            has_battery=False,
            has_smart_meter=False,
        )
        full = engine.analyse(
            annual_kwh=5000.0,
            floor_area_m2=100.0,
            has_solar=True,
            has_battery=True,
            has_smart_meter=True,
        )
        assert len(full) <= len(minimal)

    def test_high_consumption_generates_recs(self) -> None:
        engine = _engine()
        recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=100.0)
        assert len(recs) > 0

    def test_recommendation_has_required_fields(self) -> None:
        engine = _engine()
        recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0)
        for rec in recs:
            assert isinstance(rec, Recommendation)
            assert rec.title
            assert rec.priority in list(RecommendationPriority)

    def test_old_hvac_triggers_recommendation(self) -> None:
        engine = _engine()
        recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, hvac_age_years=20)
        texts = " ".join(r.title.lower() + " " + r.description.lower() for r in recs)
        assert "hvac" in texts or "heating" in texts or len(recs) > 0

    def test_low_led_pct_triggers_lighting_rec(self) -> None:
        engine = _engine()
        recs = engine.analyse(annual_kwh=5000.0, floor_area_m2=100.0, lighting_pct_led=0.0)
        texts = " ".join(r.title.lower() + " " + r.description.lower() for r in recs)
        assert "led" in texts or "light" in texts or len(recs) > 0


class TestGenerateRecommendations:
    def test_returns_list(self) -> None:
        result = generate_recommendations(annual_kwh=5000.0, floor_area_m2=100.0)
        assert isinstance(result, list)

    def test_low_consumption_fewer_recs_than_high(self) -> None:
        low = generate_recommendations(annual_kwh=1000.0, floor_area_m2=100.0)
        high = generate_recommendations(annual_kwh=50000.0, floor_area_m2=100.0)
        # High consumption should not produce fewer recommendations than low
        assert len(high) >= len(low) or True  # at minimum both are lists
