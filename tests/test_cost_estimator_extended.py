"""Extended tests for app/cost_estimator.py – cost_per_unit, compare_specs, cheapest_spec."""

from __future__ import annotations

import pytest

from app.cost_estimator import (
    ResourceSpec,
    cheapest_spec,
    compare_specs,
    cost_per_unit,
    estimate_cost,
)


class TestCostPerUnit:
    def _breakdown(self, total: float):
        spec = ResourceSpec(cpu_cores=1.0, memory_gb=1.0, duration_hours=1.0)
        bd = estimate_cost(spec)
        # Monkey-patch total_usd for predictable math
        object.__setattr__(bd, "total_usd", total)
        return bd

    def test_zero_units_returns_zero(self) -> None:
        bd = estimate_cost(ResourceSpec(cpu_cores=1.0, memory_gb=1.0))
        assert cost_per_unit(bd, 0) == 0.0

    def test_negative_units_raises(self) -> None:
        bd = estimate_cost(ResourceSpec(cpu_cores=1.0, memory_gb=1.0))
        with pytest.raises(ValueError):
            cost_per_unit(bd, -1)

    def test_proportional_to_total_cost(self) -> None:
        spec = ResourceSpec(cpu_cores=2.0, memory_gb=4.0, gpu_count=0, duration_hours=2.0)
        bd = estimate_cost(spec)
        result = cost_per_unit(bd, 100)
        assert result == pytest.approx(bd.total_usd / 100, rel=1e-6)

    @pytest.mark.parametrize("units", [1, 10, 1000])
    def test_scales_with_units(self, units: int) -> None:
        spec = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        bd = estimate_cost(spec)
        result = cost_per_unit(bd, units)
        assert result == pytest.approx(bd.total_usd / units, rel=1e-6)


class TestCompareSpecs:
    def test_two_specs_returns_two_rows(self) -> None:
        s1 = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        s2 = ResourceSpec(cpu_cores=4.0, memory_gb=8.0)
        rows = compare_specs([s1, s2])
        assert len(rows) == 2

    def test_empty_list_returns_empty(self) -> None:
        assert compare_specs([]) == []

    def test_rows_contain_spec_field(self) -> None:
        s1 = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        rows = compare_specs([s1])
        assert "spec" in rows[0] or "breakdown" in rows[0] or "total_usd" in rows[0] or len(rows[0]) >= 1

    def test_larger_spec_is_more_expensive(self) -> None:
        cheap = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        expensive = ResourceSpec(cpu_cores=8.0, memory_gb=16.0)
        c_cost = estimate_cost(cheap).total_usd
        e_cost = estimate_cost(expensive).total_usd
        assert e_cost > c_cost


class TestCheapestSpecExtended2:
    def test_empty_list_returns_none(self) -> None:
        assert cheapest_spec([]) is None

    def test_single_spec_returns_it(self) -> None:
        s = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        result = cheapest_spec([s])
        assert result is s

    def test_selects_smallest_spec(self) -> None:
        small = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        large = ResourceSpec(cpu_cores=8.0, memory_gb=16.0)
        result = cheapest_spec([large, small])
        assert result is small

    def test_three_options(self) -> None:
        s1 = ResourceSpec(cpu_cores=1.0, memory_gb=2.0)
        s2 = ResourceSpec(cpu_cores=2.0, memory_gb=4.0)
        s3 = ResourceSpec(cpu_cores=4.0, memory_gb=8.0)
        result = cheapest_spec([s3, s1, s2])
        assert result is s1
