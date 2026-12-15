"""Benchmarking tests for Eco-Track."""

from __future__ import annotations

import pytest

from app.benchmark import (
    REGIONAL_BENCHMARKS,
    compare_to_benchmarks,
    reduction_pathway,
)


def test_compare_returns_required_keys():
    result = compare_to_benchmarks(5000.0)
    for key in ["user_co2_kg", "region", "benchmark_co2_kg", "absolute_diff_kg", "rating"]:
        assert key in result


def test_compare_global_average_above():
    result = compare_to_benchmarks(10000.0, region="global_average")
    assert result["absolute_diff_kg"] > 0


def test_compare_global_average_below():
    result = compare_to_benchmarks(1000.0, region="global_average")
    assert result["absolute_diff_kg"] < 0


def test_compare_unknown_region_fallback():
    result = compare_to_benchmarks(5000.0, region="nonexistent_region")
    assert result["region"] == "global_average"


@pytest.mark.parametrize(
    "co2_kg,expected_rating",
    [
        (500, "outstanding"),
        (3500, "good"),
        (4800, "average"),
        (7000, "below_average"),
        (12000, "poor"),
    ],
)
def test_rating_bands(co2_kg, expected_rating):
    result = compare_to_benchmarks(co2_kg, region="global_average")
    assert result["rating"] == expected_rating


def test_reduction_pathway_length():
    pathway = reduction_pathway(10000, target_co2_kg=2000, years=5)
    assert len(pathway) == 5


def test_reduction_pathway_decreasing():
    pathway = reduction_pathway(10000, target_co2_kg=2000, years=5)
    targets = [p["target_co2_kg"] for p in pathway]
    assert all(targets[i] > targets[i + 1] for i in range(len(targets) - 1))


def test_reduction_pathway_reaches_target():
    pathway = reduction_pathway(10000, target_co2_kg=2000, years=10)
    assert pathway[-1]["target_co2_kg"] == pytest.approx(2000.0, abs=1.0)


def test_reduction_pathway_zero_years():
    pathway = reduction_pathway(10000, years=0)
    assert pathway == []


def test_regional_benchmarks_has_paris_target():
    assert "paris_agreement_target" in REGIONAL_BENCHMARKS
    assert REGIONAL_BENCHMARKS["paris_agreement_target"] == 2000
