"""Extended benchmark tests for Eco-Track sustainability comparisons."""

from __future__ import annotations

import pytest

from app.benchmark import (
    REGIONAL_BENCHMARKS,
    compare_to_benchmarks,
    reduction_pathway,
)


def test_compare_known_region_returns_correct_benchmark():
    result = compare_to_benchmarks(5000.0, region="global_average")
    assert result["benchmark_co2_kg"] == REGIONAL_BENCHMARKS["global_average"]


def test_compare_unknown_region_falls_back_to_global():
    result = compare_to_benchmarks(5000.0, region="nonexistent_region")
    assert result["region"] == "global_average"


def test_compare_above_benchmark_positive_diff():
    benchmark = REGIONAL_BENCHMARKS["global_average"]
    result = compare_to_benchmarks(benchmark + 1000.0, region="global_average")
    assert result["absolute_diff_kg"] > 0


def test_compare_below_benchmark_negative_diff():
    benchmark = REGIONAL_BENCHMARKS["global_average"]
    result = compare_to_benchmarks(benchmark - 1000.0, region="global_average")
    assert result["absolute_diff_kg"] < 0


def test_compare_returns_all_benchmark_keys():
    result = compare_to_benchmarks(4600.0)
    assert "user_co2_kg" in result
    assert "rating" in result
    assert "vs_paris_target_kg" in result
    assert "all_benchmarks" in result


@pytest.mark.parametrize("region", list(REGIONAL_BENCHMARKS.keys()))
def test_compare_all_regions_no_error(region: str):
    if REGIONAL_BENCHMARKS[region] > 0:
        result = compare_to_benchmarks(5000.0, region=region)
        assert isinstance(result["rating"], str)


def test_rating_outstanding_for_very_low_footprint():
    low_footprint = REGIONAL_BENCHMARKS["global_average"] * 0.5
    result = compare_to_benchmarks(low_footprint, region="global_average")
    assert result["rating"] == "outstanding"


def test_rating_poor_for_very_high_footprint():
    high_footprint = REGIONAL_BENCHMARKS["global_average"] * 2.0
    result = compare_to_benchmarks(high_footprint, region="global_average")
    assert result["rating"] == "poor"


def test_reduction_pathway_length_equals_years():
    pathway = reduction_pathway(current_co2_kg=10000.0, target_co2_kg=2000.0, years=10)
    assert len(pathway) == 10


def test_reduction_pathway_last_year_reaches_target():
    pathway = reduction_pathway(current_co2_kg=10000.0, target_co2_kg=2000.0, years=10)
    assert pathway[-1]["target_co2_kg"] == pytest.approx(2000.0, abs=1.0)


def test_reduction_pathway_empty_when_already_at_target():
    pathway = reduction_pathway(current_co2_kg=1000.0, target_co2_kg=2000.0, years=10)
    assert pathway == []


def test_reduction_pathway_empty_for_zero_years():
    pathway = reduction_pathway(current_co2_kg=10000.0, target_co2_kg=2000.0, years=0)
    assert pathway == []


def test_reduction_pathway_has_required_keys():
    pathway = reduction_pathway(current_co2_kg=8000.0, target_co2_kg=2000.0, years=5)
    for step in pathway:
        assert "year" in step
        assert "target_co2_kg" in step
        assert "required_reduction_pct" in step


def test_reduction_pathway_monotonically_decreasing():
    pathway = reduction_pathway(current_co2_kg=12000.0, target_co2_kg=2000.0, years=8)
    targets = [s["target_co2_kg"] for s in pathway]
    assert targets == sorted(targets, reverse=True)
