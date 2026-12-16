"""Extended tests for recommendation module."""
import pytest
from app.recommendation import generate_recommendations, RecommendationEngine


class TestGenerateRecommendations:
    def test_returns_list(self):
        result = generate_recommendations(50000.0, 500.0)
        assert isinstance(result, list)

    def test_each_rec_has_expected_keys(self):
        result = generate_recommendations(50000.0, 500.0)
        expected_keys = {"id", "category", "priority", "title", "estimated_annual_savings_kwh"}
        for rec in result:
            assert expected_keys.issubset(rec.keys())

    def test_no_solar_no_smart_meter_generates_recs(self):
        result = generate_recommendations(50000.0, 500.0, has_solar=False, has_smart_meter=False)
        assert len(result) >= 1

    def test_low_eui_fewer_recs(self):
        low = generate_recommendations(1000.0, 500.0)
        high = generate_recommendations(100000.0, 500.0)
        assert len(high) >= len(low)


class TestRecommendationEngine:
    def test_smart_meter_recommendation(self):
        engine = RecommendationEngine(tariff_rate=0.15)
        recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=200.0, has_smart_meter=False)
        titles = [r.title for r in recs]
        assert any("smart" in t.lower() or "Smart" in t for t in titles)

    def test_led_recommendation_when_no_led(self):
        engine = RecommendationEngine(tariff_rate=0.15)
        recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=200.0, lighting_pct_led=0.0)
        titles = [r.title for r in recs]
        assert any("led" in t.lower() or "LED" in t or "light" in t.lower() for t in titles)

    def test_no_led_recommendation_when_full_led(self):
        engine = RecommendationEngine(tariff_rate=0.15)
        recs = engine.analyse(annual_kwh=20000.0, floor_area_m2=200.0, lighting_pct_led=100.0)
        titles = [r.title for r in recs]
        assert not any("led" in t.lower() or "LED" in t for t in titles)

    def test_all_recs_have_positive_savings(self):
        engine = RecommendationEngine(tariff_rate=0.20)
        recs = engine.analyse(annual_kwh=50000.0, floor_area_m2=500.0)
        for rec in recs:
            assert rec.estimated_annual_savings_kwh >= 0.0
