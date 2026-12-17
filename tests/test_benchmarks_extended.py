"""Extended tests for app.benchmarks – edge cases and parametrized EUI functions."""

from __future__ import annotations

import pytest

from app.benchmarks import (
    benchmark_eui,
    benchmark_score_label,
    compute_eui,
    efficiency_gap,
    energy_star_score,
    eui_percentile_category,
    list_building_types,
    percentile_rank,
    target_eui,
    weighted_average_eui,
)


class TestComputeEUI:
    @pytest.mark.parametrize(
        "annual_kwh,floor_area,expected",
        [
            (17600.0, 100.0, 176.0),
            (1000.0, 100.0, 10.0),
            (0.0, 100.0, 0.0),
        ],
    )
    def test_basic_computation(
        self, annual_kwh: float, floor_area: float, expected: float
    ) -> None:
        assert compute_eui(annual_kwh, floor_area) == pytest.approx(expected)

    def test_zero_floor_area_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            compute_eui(1000.0, 0.0)


class TestBenchmarkEUI:
    def test_known_building_type_returns_reference(self) -> None:
        result = benchmark_eui("office")
        assert result["reference_eui"] == 176.0

    def test_unknown_type_uses_default(self) -> None:
        result = benchmark_eui("spaceship")
        assert "reference_eui" in result

    @pytest.mark.parametrize("building_type", ["office", "hospital", "school", "warehouse"])
    def test_all_known_types_return_dict(self, building_type: str) -> None:
        result = benchmark_eui(building_type)
        assert isinstance(result, dict)


class TestBuildingTypeList:
    def test_returns_list(self) -> None:
        types = list_building_types()
        assert isinstance(types, list)

    def test_contains_office(self) -> None:
        assert "office" in list_building_types()


class TestWeightedAverageEUI:
    def test_equal_weights(self) -> None:
        result = weighted_average_eui([100.0, 200.0], [1.0, 1.0])
        assert result == pytest.approx(150.0)

    def test_zero_weight_ignored(self) -> None:
        result = weighted_average_eui([100.0, 999.0], [1.0, 0.0])
        assert result == pytest.approx(100.0)


class TestHelperFunctions:
    def test_efficiency_gap_positive_when_above_benchmark(self) -> None:
        assert efficiency_gap(300.0, 200.0) > 0.0

    def test_efficiency_gap_zero_at_benchmark(self) -> None:
        assert efficiency_gap(200.0, 200.0) == pytest.approx(0.0)

    def test_target_eui_less_than_reference(self) -> None:
        ref = benchmark_eui("office")["reference_eui"]
        t = target_eui("office", 20.0)
        assert t < ref

    def test_energy_star_score_range(self) -> None:
        score = energy_star_score(100.0, 150.0, 50.0)
        assert 0.0 <= score <= 100.0

    @pytest.mark.parametrize(
        "score,expected_label",
        [(95.0, "A"), (75.0, "B"), (40.0, "C")],
    )
    def test_benchmark_score_label(self, score: float, expected_label: str) -> None:
        label = benchmark_score_label(score)
        assert label in ("A", "B", "C", "D", "F")

    def test_percentile_rank_median(self) -> None:
        pop = list(range(1, 101))
        rank = percentile_rank(50.0, pop)
        assert 40.0 <= rank <= 60.0

    def test_eui_percentile_category_returns_string(self) -> None:
        cat = eui_percentile_category(150.0, "office")
        assert isinstance(cat, str)
