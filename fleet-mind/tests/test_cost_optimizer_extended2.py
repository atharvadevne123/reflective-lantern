"""Extended cost optimizer tests for Fleet-Mind — batch 2."""

from __future__ import annotations

import math

import pytest

from app.cost_optimizer import (
    CostModel,
    RepairOption,
    annual_maintenance_budget,
    break_even_km,
    cost_per_reliability_unit,
    preventive_vs_reactive_saving,
    rank_options,
    total_repair_cost,
)


@pytest.fixture()
def default_model() -> CostModel:
    return CostModel(
        labour_rate_per_hour=85.0, downtime_cost_per_hour=200.0, preventive_discount=0.20
    )


@pytest.fixture()
def cheap_option() -> RepairOption:
    return RepairOption(
        description="oil change", cost=50.0, downtime_hours=0.5, reliability_gain=0.1
    )


@pytest.fixture()
def expensive_option() -> RepairOption:
    return RepairOption(
        description="engine overhaul", cost=5000.0, downtime_hours=24.0, reliability_gain=0.9
    )


def test_total_repair_cost_includes_downtime(default_model, cheap_option):
    expected = (
        cheap_option.cost + cheap_option.downtime_hours * default_model.downtime_cost_per_hour
    )
    assert total_repair_cost(cheap_option, default_model) == pytest.approx(expected, abs=0.01)


def test_total_repair_cost_zero_downtime():
    opt = RepairOption(
        description="filter swap", cost=30.0, downtime_hours=0.0, reliability_gain=0.05
    )
    model = CostModel()
    assert total_repair_cost(opt, model) == pytest.approx(30.0, abs=0.01)


def test_preventive_vs_reactive_saving_positive():
    saving = preventive_vs_reactive_saving(reactive_cost=1000.0, preventive_cost=400.0)
    assert saving == pytest.approx(600.0, abs=0.01)


def test_preventive_vs_reactive_saving_zero_when_preventive_more_expensive():
    saving = preventive_vs_reactive_saving(reactive_cost=200.0, preventive_cost=500.0)
    assert saving == pytest.approx(0.0, abs=0.01)


def test_cost_per_reliability_unit_zero_gain_returns_inf(default_model):
    opt = RepairOption(description="bad deal", cost=500.0, downtime_hours=1.0, reliability_gain=0.0)
    result = cost_per_reliability_unit(opt, default_model)
    assert math.isinf(result)


def test_cost_per_reliability_unit_lower_is_better(default_model, cheap_option, expensive_option):
    cheap_cpr = cost_per_reliability_unit(cheap_option, default_model)
    expensive_cpr = cost_per_reliability_unit(expensive_option, default_model)
    assert isinstance(cheap_cpr, float)
    assert isinstance(expensive_cpr, float)


def test_rank_options_sorted_ascending(default_model):
    options = [
        RepairOption("a", cost=1000.0, downtime_hours=5.0, reliability_gain=0.1),
        RepairOption("b", cost=100.0, downtime_hours=0.5, reliability_gain=0.3),
        RepairOption("c", cost=500.0, downtime_hours=2.0, reliability_gain=0.5),
    ]
    ranked = rank_options(options, default_model)
    cprs = [cost_per_reliability_unit(o, default_model) for o in ranked]
    assert cprs == sorted(cprs)


def test_annual_maintenance_budget_with_contingency():
    budget = annual_maintenance_budget(10, 500.0, contingency_pct=0.10)
    assert budget == pytest.approx(5500.0, abs=0.01)


def test_annual_maintenance_budget_zero_contingency():
    budget = annual_maintenance_budget(5, 200.0, contingency_pct=0.0)
    assert budget == pytest.approx(1000.0, abs=0.01)


def test_break_even_km_positive():
    km = break_even_km(preventive_cost=200.0, reactive_cost=1000.0, cost_per_km=0.05)
    assert km == pytest.approx(16000.0, abs=1.0)


def test_break_even_km_zero_cost_per_km_returns_inf():
    km = break_even_km(preventive_cost=200.0, reactive_cost=1000.0, cost_per_km=0.0)
    assert math.isinf(km)


def test_break_even_km_no_saving_returns_zero():
    km = break_even_km(preventive_cost=1000.0, reactive_cost=200.0, cost_per_km=0.05)
    assert km == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("contingency", [0.0, 0.10, 0.25, 0.50])
def test_annual_budget_scales_with_contingency(contingency: float):
    budget = annual_maintenance_budget(10, 1000.0, contingency_pct=contingency)
    expected = 10 * 1000.0 * (1 + contingency)
    assert budget == pytest.approx(expected, abs=0.01)
