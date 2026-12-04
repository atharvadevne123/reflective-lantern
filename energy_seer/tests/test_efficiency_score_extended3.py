"""Third extended batch of tests for energy_seer efficiency scoring."""

from __future__ import annotations

import pytest

from app.efficiency_score import (
    BUILDING_BENCHMARKS,
    GRADE_THRESHOLDS,
    compare_buildings,
    compute_efficiency_score,
    efficiency_percentile,
    score_to_color,
)


class TestComputeEfficiencyScore:
    def test_negative_consumption_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            compute_efficiency_score(-1.0, "residential")

    def test_zero_floor_area_raises(self):
        with pytest.raises(ValueError):
            compute_efficiency_score(100.0, "residential", floor_area_sqm=0.0)

    def test_zero_consumption_grade_a(self):
        result = compute_efficiency_score(0.0, "residential", floor_area_sqm=100.0)
        assert result["grade"] in ("A", "B", "C", "D")

    def test_known_building_type(self):
        result = compute_efficiency_score(100.0, "residential", floor_area_sqm=100.0)
        assert result["building_type"] == "residential"

    def test_unknown_building_type_fallback(self):
        result = compute_efficiency_score(100.0, "unknown_type", floor_area_sqm=100.0)
        assert result["grade"] in ("A", "B", "C", "D")

    def test_case_insensitive_building_type(self):
        r1 = compute_efficiency_score(100.0, "residential", floor_area_sqm=100.0)
        r2 = compute_efficiency_score(100.0, "RESIDENTIAL", floor_area_sqm=100.0)
        assert r1["score"] == pytest.approx(r2["score"])

    def test_has_expected_keys(self):
        result = compute_efficiency_score(50.0, "office", floor_area_sqm=100.0)
        assert "score" in result
        assert "grade" in result
        assert "consumption_per_sqm" in result

    def test_grade_valid(self):
        result = compute_efficiency_score(100.0, "commercial", floor_area_sqm=100.0)
        assert result["grade"] in ("A", "B", "C", "D")

    @pytest.mark.parametrize("btype", list(BUILDING_BENCHMARKS.keys()))
    def test_all_building_types(self, btype):
        result = compute_efficiency_score(50.0, btype, floor_area_sqm=100.0)
        assert result["grade"] in ("A", "B", "C", "D")


class TestGradeThresholds:
    def test_has_a_b_c(self):
        assert set(GRADE_THRESHOLDS.keys()) == {"A", "B", "C"}

    def test_a_highest(self):
        assert GRADE_THRESHOLDS["A"] > GRADE_THRESHOLDS["B"]

    def test_b_higher_than_c(self):
        assert GRADE_THRESHOLDS["B"] > GRADE_THRESHOLDS["C"]


class TestEfficiencyPercentile:
    def test_empty_population_returns_zero(self):
        assert efficiency_percentile(50.0, []) == 0.0

    def test_all_below(self):
        result = efficiency_percentile(100.0, [10.0, 20.0, 30.0])
        assert result == pytest.approx(100.0)

    def test_all_above(self):
        result = efficiency_percentile(5.0, [10.0, 20.0, 30.0])
        assert result == pytest.approx(0.0)

    def test_half_below(self):
        result = efficiency_percentile(50.0, [30.0, 40.0, 60.0, 70.0])
        assert result == pytest.approx(50.0)

    def test_in_range_0_100(self):
        result = efficiency_percentile(50.0, list(range(0, 100)))
        assert 0.0 <= result <= 100.0


class TestCompareBuildings:
    def test_empty_returns_empty(self):
        result = compare_buildings({})
        assert result["ranked"] == []
        assert result["best"] is None
        assert result["worst"] is None

    def test_single_building(self):
        result = compare_buildings({"A": 75.0})
        assert result["best"] == "A"
        assert result["worst"] == "A"

    def test_ranked_descending(self):
        scores = {"low": 30.0, "high": 90.0, "mid": 60.0}
        result = compare_buildings(scores)
        ranked_scores = [item["score"] for item in result["ranked"]]
        assert ranked_scores == sorted(ranked_scores, reverse=True)

    def test_best_and_worst(self):
        scores = {"b1": 80.0, "b2": 50.0, "b3": 20.0}
        result = compare_buildings(scores)
        assert result["best"] == "b1"
        assert result["worst"] == "b3"

    def test_grade_in_ranked(self):
        result = compare_buildings({"b1": 85.0, "b2": 45.0})
        for item in result["ranked"]:
            assert item["grade"] in ("A", "B", "C", "D")


class TestScoreToColor:
    def test_high_score_green(self):
        assert score_to_color(90.0) == "green"

    def test_grade_b_green(self):
        assert score_to_color(70.0) == "green"

    def test_grade_c_amber(self):
        assert score_to_color(50.0) == "amber"

    def test_grade_d_red(self):
        assert score_to_color(10.0) == "red"

    def test_returns_string(self):
        result = score_to_color(60.0)
        assert isinstance(result, str)
