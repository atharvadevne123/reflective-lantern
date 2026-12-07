"""Extended tests for energy_seer app/efficiency_score.py (batch 2)."""

from __future__ import annotations

import pytest

from app.efficiency_score import (
    BUILDING_BENCHMARKS,
    compare_buildings,
    compute_efficiency_score,
    efficiency_delta,
    efficiency_percentile,
    efficiency_trend,
    normalised_efficiency_index,
    score_to_color,
)


class TestComputeEfficiencyScoreExtended:
    def test_negative_consumption_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_efficiency_score(-1.0, "residential")

    def test_zero_floor_area_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_efficiency_score(100.0, "residential", floor_area_sqm=0.0)

    def test_negative_floor_area_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_efficiency_score(100.0, "residential", floor_area_sqm=-10.0)

    def test_all_expected_keys_present(self) -> None:
        result = compute_efficiency_score(100.0, "residential")
        for key in ("score", "grade", "consumption_per_sqm", "benchmark_per_sqm", "building_type"):
            assert key in result

    def test_case_insensitive_building_type(self) -> None:
        r1 = compute_efficiency_score(100.0, "RESIDENTIAL")
        r2 = compute_efficiency_score(100.0, "residential")
        assert r1["score"] == r2["score"]

    def test_unknown_building_type_uses_default(self) -> None:
        result = compute_efficiency_score(100.0, "spaceship")
        assert isinstance(result["score"], float)

    def test_zero_consumption_high_score(self) -> None:
        result = compute_efficiency_score(0.0, "residential")
        assert result["score"] > 50.0

    @pytest.mark.parametrize("btype", list(BUILDING_BENCHMARKS.keys()))
    def test_known_building_types(self, btype: str) -> None:
        result = compute_efficiency_score(100.0, btype, floor_area_sqm=100.0)
        assert 0.0 <= result["score"] <= 100.0

    def test_grade_always_a_through_d(self) -> None:
        result = compute_efficiency_score(500.0, "residential", floor_area_sqm=100.0)
        assert result["grade"] in {"A", "B", "C", "D"}


class TestEfficiencyDeltaExtended:
    def test_improved_direction(self) -> None:
        result = efficiency_delta(50.0, 70.0)
        assert result["direction"] == "improved"
        assert result["delta"] == pytest.approx(20.0)

    def test_degraded_direction(self) -> None:
        result = efficiency_delta(70.0, 50.0)
        assert result["direction"] == "degraded"
        assert result["delta"] == pytest.approx(-20.0)

    def test_unchanged_direction(self) -> None:
        result = efficiency_delta(60.0, 60.0)
        assert result["direction"] == "unchanged"
        assert result["delta"] == pytest.approx(0.0)

    def test_grade_keys_present(self) -> None:
        result = efficiency_delta(45.0, 85.0)
        assert "grade_before" in result
        assert "grade_after" in result


class TestEfficiencyTrendExtended:
    def test_empty_scores_returns_stable(self) -> None:
        result = efficiency_trend([])
        assert result["trend"] == "stable"
        assert result["mean"] == pytest.approx(0.0)

    def test_improving_trend(self) -> None:
        scores = [50.0, 55.0, 60.0, 65.0, 70.0]
        result = efficiency_trend(scores)
        assert result["trend"] == "improving"

    def test_declining_trend(self) -> None:
        scores = [70.0, 65.0, 60.0, 55.0, 50.0]
        result = efficiency_trend(scores)
        assert result["trend"] == "declining"

    def test_stable_trend(self) -> None:
        scores = [60.0, 60.5, 60.0, 60.5]
        result = efficiency_trend(scores)
        assert result["trend"] == "stable"

    def test_all_expected_keys(self) -> None:
        result = efficiency_trend([70.0, 80.0])
        for key in ("mean", "min", "max", "trend", "latest_grade"):
            assert key in result

    def test_max_min_correct(self) -> None:
        scores = [40.0, 70.0, 90.0]
        result = efficiency_trend(scores)
        assert result["min"] == pytest.approx(40.0)
        assert result["max"] == pytest.approx(90.0)


class TestNormalisedEfficiencyIndex:
    def test_zero_floor_area_returns_zero(self) -> None:
        assert normalised_efficiency_index(100.0, "residential", 0.0) == pytest.approx(0.0)

    def test_zero_occupancy_hours_returns_zero(self) -> None:
        assert normalised_efficiency_index(
            100.0, "residential", 100.0, occupancy_hours=0.0
        ) == pytest.approx(0.0)

    def test_result_between_zero_and_one(self) -> None:
        result = normalised_efficiency_index(100.0, "commercial", 200.0, occupancy_hours=8.0)
        assert 0.0 <= result <= 1.0

    def test_less_consumption_higher_index(self) -> None:
        low = normalised_efficiency_index(100.0, "commercial", 100.0)
        high = normalised_efficiency_index(10.0, "commercial", 100.0)
        assert high >= low


class TestEfficiencyPercentile:
    def test_empty_population_returns_zero(self) -> None:
        assert efficiency_percentile(70.0, []) == pytest.approx(0.0)

    def test_all_below_returns_100(self) -> None:
        population = [10.0, 20.0, 30.0]
        assert efficiency_percentile(50.0, population) == pytest.approx(100.0)

    def test_all_above_returns_zero(self) -> None:
        population = [70.0, 80.0, 90.0]
        assert efficiency_percentile(50.0, population) == pytest.approx(0.0)

    def test_percentile_in_range(self) -> None:
        population = [30.0, 50.0, 70.0, 80.0, 90.0]
        result = efficiency_percentile(60.0, population)
        assert 0.0 <= result <= 100.0


class TestCompareBuildings:
    def test_empty_returns_empty_result(self) -> None:
        result = compare_buildings({})
        assert result["ranked"] == []
        assert result["best"] is None
        assert result["worst"] is None

    def test_best_is_highest_score(self) -> None:
        scores = {"A": 90.0, "B": 60.0, "C": 40.0}
        result = compare_buildings(scores)
        assert result["best"] == "A"

    def test_worst_is_lowest_score(self) -> None:
        scores = {"A": 90.0, "B": 60.0, "C": 40.0}
        result = compare_buildings(scores)
        assert result["worst"] == "C"

    def test_ranked_descending(self) -> None:
        scores = {"A": 50.0, "B": 90.0, "C": 70.0}
        result = compare_buildings(scores)
        ranked_scores = [item["score"] for item in result["ranked"]]
        assert ranked_scores == sorted(ranked_scores, reverse=True)


class TestScoreToColor:
    @pytest.mark.parametrize(
        ("score", "expected_color"),
        [
            (90.0, "green"),
            (70.0, "green"),
            (45.0, "amber"),
            (20.0, "red"),
        ],
    )
    def test_color_mapping(self, score: float, expected_color: str) -> None:
        assert score_to_color(score) == expected_color

    def test_always_valid_color(self) -> None:
        valid_colors = {"green", "amber", "red"}
        for score in [0.0, 25.0, 50.0, 75.0, 100.0]:
            assert score_to_color(score) in valid_colors
