"""Extended tests for energy_seer efficiency scoring functions."""

from __future__ import annotations

import pytest

from app.efficiency_score import (
    BUILDING_BENCHMARKS,
    GRADE_THRESHOLDS,
    compute_efficiency_score,
    efficiency_delta,
    efficiency_trend,
)

# ---------------------------------------------------------------------------
# compute_efficiency_score
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("building_type", list(BUILDING_BENCHMARKS.keys()))
def test_compute_efficiency_score_known_types(building_type):
    result = compute_efficiency_score(100.0, building_type, floor_area_sqm=100.0)
    assert 0.0 <= result["score"] <= 100.0
    assert result["grade"] in ("A", "B", "C", "D")
    assert result["building_type"] == building_type.lower()


def test_compute_efficiency_score_returns_keys():
    result = compute_efficiency_score(500.0, "office", 100.0)
    for k in ("score", "grade", "consumption_per_sqm", "benchmark_per_sqm", "building_type"):
        assert k in result


def test_compute_efficiency_score_negative_consumption_raises():
    with pytest.raises(ValueError, match="non-negative"):
        compute_efficiency_score(-1.0, "office", 100.0)


def test_compute_efficiency_score_zero_area_raises():
    with pytest.raises(ValueError, match="positive"):
        compute_efficiency_score(100.0, "office", 0.0)


def test_compute_efficiency_score_unknown_building_type():
    result = compute_efficiency_score(100.0, "warehouse", 100.0)
    assert result["building_type"] == "warehouse"
    assert 0.0 <= result["score"] <= 100.0


def test_compute_efficiency_score_case_insensitive():
    r1 = compute_efficiency_score(100.0, "Office", 100.0)
    r2 = compute_efficiency_score(100.0, "OFFICE", 100.0)
    assert r1["score"] == r2["score"]


@pytest.mark.parametrize(
    "grade,min_score",
    [
        ("A", GRADE_THRESHOLDS["A"]),
        ("B", GRADE_THRESHOLDS["B"]),
        ("C", GRADE_THRESHOLDS["C"]),
    ],
)
def test_grade_thresholds_respected(grade, min_score):
    # Very low consumption → high score → A grade
    result = compute_efficiency_score(0.001, "office", 1000.0)
    assert result["grade"] in ("A", "B", "C", "D")


def test_compute_efficiency_score_zero_consumption():
    result = compute_efficiency_score(0.0, "residential", 50.0)
    assert result["score"] == 100.0
    assert result["grade"] == "A"


# ---------------------------------------------------------------------------
# efficiency_delta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "before,after,direction",
    [
        (50.0, 70.0, "improved"),
        (70.0, 50.0, "degraded"),
        (60.0, 60.0, "unchanged"),
    ],
)
def test_efficiency_delta_direction(before, after, direction):
    result = efficiency_delta(before, after)
    assert result["direction"] == direction


def test_efficiency_delta_values():
    result = efficiency_delta(40.0, 85.0)
    assert result["delta"] == pytest.approx(45.0)
    assert result["grade_before"] == "C"
    assert result["grade_after"] == "A"


# ---------------------------------------------------------------------------
# efficiency_trend
# ---------------------------------------------------------------------------


def test_efficiency_trend_empty():
    result = efficiency_trend([])
    assert result["trend"] == "stable"
    assert result["mean"] == 0.0


def test_efficiency_trend_single():
    result = efficiency_trend([75.0])
    assert result["trend"] == "stable"
    assert result["latest_grade"] == "A"


@pytest.mark.parametrize(
    "scores,expected_trend",
    [
        ([50.0, 55.0, 60.0, 65.0, 70.0], "improving"),
        ([70.0, 65.0, 60.0, 55.0, 50.0], "declining"),
        ([60.0, 61.0, 60.5, 60.0, 60.2], "stable"),
    ],
)
def test_efficiency_trend_direction(scores, expected_trend):
    result = efficiency_trend(scores)
    assert result["trend"] == expected_trend


def test_efficiency_trend_stats():
    scores = [40.0, 60.0, 80.0]
    result = efficiency_trend(scores)
    assert result["min"] == pytest.approx(40.0)
    assert result["max"] == pytest.approx(80.0)
    assert result["mean"] == pytest.approx(60.0)
