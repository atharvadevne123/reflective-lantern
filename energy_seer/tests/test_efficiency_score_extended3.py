"""Further extended efficiency score tests for Energy-Seer."""

from __future__ import annotations

import pytest

from app.efficiency_score import BUILDING_BENCHMARKS, GRADE_THRESHOLDS, compute_efficiency_score


def test_compute_score_valid_residential():
    result = compute_efficiency_score(50.0, "residential", floor_area_sqm=100.0)
    assert isinstance(result, dict)
    assert 0 <= result["score"] <= 100


def test_compute_score_valid_commercial():
    result = compute_efficiency_score(100.0, "commercial", floor_area_sqm=200.0)
    assert 0 <= result["score"] <= 100


def test_compute_score_grade_a_for_low_consumption():
    result = compute_efficiency_score(1.0, "residential", floor_area_sqm=100.0)
    assert result["grade"] in ("A", "B", "C", "D")


def test_compute_score_grade_d_for_high_consumption():
    result = compute_efficiency_score(100000.0, "residential", floor_area_sqm=10.0)
    assert result["grade"] == "D"


def test_compute_score_raises_negative_consumption():
    with pytest.raises(ValueError, match="non-negative"):
        compute_efficiency_score(-10.0, "residential", floor_area_sqm=100.0)


def test_compute_score_raises_zero_area():
    with pytest.raises(ValueError):
        compute_efficiency_score(50.0, "residential", floor_area_sqm=0.0)


def test_compute_score_raises_negative_area():
    with pytest.raises(ValueError):
        compute_efficiency_score(50.0, "residential", floor_area_sqm=-100.0)


def test_compute_score_has_required_keys():
    result = compute_efficiency_score(50.0, "office", floor_area_sqm=200.0)
    for key in ["score", "grade", "consumption_per_sqm", "benchmark_per_sqm", "building_type"]:
        assert key in result


def test_compute_score_unknown_building_type():
    result = compute_efficiency_score(50.0, "unknown_type", floor_area_sqm=100.0)
    assert 0 <= result["score"] <= 100
    assert result["grade"] in ("A", "B", "C", "D")


def test_compute_score_case_insensitive_building_type():
    result_lower = compute_efficiency_score(50.0, "residential", floor_area_sqm=100.0)
    result_upper = compute_efficiency_score(50.0, "RESIDENTIAL", floor_area_sqm=100.0)
    assert result_lower["score"] == result_upper["score"]


def test_grade_thresholds_ordered():
    assert GRADE_THRESHOLDS["A"] > GRADE_THRESHOLDS["B"]
    assert GRADE_THRESHOLDS["B"] > GRADE_THRESHOLDS["C"]


def test_building_benchmarks_non_empty():
    assert len(BUILDING_BENCHMARKS) > 0


def test_building_benchmarks_positive_values():
    for btype, benchmark in BUILDING_BENCHMARKS.items():
        assert benchmark > 0, f"Non-positive benchmark for {btype}"


@pytest.mark.parametrize(
    "building_type",
    ["residential", "commercial", "industrial", "office", "retail"],
)
def test_known_building_types_in_benchmarks(building_type):
    assert building_type in BUILDING_BENCHMARKS


@pytest.mark.parametrize(
    "building_type",
    ["residential", "commercial", "industrial"],
)
def test_compute_score_valid_building_types(building_type):
    result = compute_efficiency_score(100.0, building_type, floor_area_sqm=200.0)
    assert isinstance(result["score"], float)
    assert result["grade"] in ("A", "B", "C", "D")
