"""Tests for app.carbon_budget module."""

from __future__ import annotations

import pytest

from app.carbon_budget import (
    CarbonBudgetResult,
    EmissionEntry,
    ScopeCategory,
    analyse_budget,
    carbon_intensity,
    emissions_by_scope,
    linear_reduction_pathway,
    reduction_target_kg,
    total_emissions,
)


def _entry(scope: ScopeCategory, kg: float) -> EmissionEntry:
    return EmissionEntry(category="test", scope=scope, kg_co2e=kg)


class TestTotalEmissions:
    def test_sums_correctly(self) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 100.0), _entry(ScopeCategory.SCOPE_2, 50.0)]
        assert total_emissions(entries) == pytest.approx(150.0)

    def test_empty_list_zero(self) -> None:
        assert total_emissions([]) == pytest.approx(0.0)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            total_emissions([_entry(ScopeCategory.SCOPE_1, -10.0)])

    @pytest.mark.parametrize("n", [1, 5, 10])
    def test_parametrized_count(self, n: int) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 100.0)] * n
        assert total_emissions(entries) == pytest.approx(100.0 * n)


class TestEmissionsByScope:
    def test_filters_scope(self) -> None:
        entries = [
            _entry(ScopeCategory.SCOPE_1, 200.0),
            _entry(ScopeCategory.SCOPE_2, 100.0),
            _entry(ScopeCategory.SCOPE_3, 50.0),
        ]
        assert emissions_by_scope(entries, ScopeCategory.SCOPE_1) == pytest.approx(200.0)

    def test_empty_scope_zero(self) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 100.0)]
        assert emissions_by_scope(entries, ScopeCategory.SCOPE_2) == pytest.approx(0.0)

    @pytest.mark.parametrize("scope", list(ScopeCategory))
    def test_all_scopes(self, scope: ScopeCategory) -> None:
        entries = [_entry(scope, 300.0)]
        assert emissions_by_scope(entries, scope) == pytest.approx(300.0)


class TestReductionTargetKg:
    def test_50_percent(self) -> None:
        assert reduction_target_kg(1000.0, 50.0) == pytest.approx(500.0)

    def test_zero_reduction(self) -> None:
        assert reduction_target_kg(1000.0, 0.0) == pytest.approx(1000.0)

    def test_100_reduction_zero(self) -> None:
        assert reduction_target_kg(1000.0, 100.0) == pytest.approx(0.0)

    def test_negative_baseline_raises(self) -> None:
        with pytest.raises(ValueError):
            reduction_target_kg(-100.0, 50.0)

    def test_invalid_pct_raises(self) -> None:
        with pytest.raises(ValueError):
            reduction_target_kg(1000.0, 110.0)


class TestLinearReductionPathway:
    def test_length(self) -> None:
        pathway = linear_reduction_pathway(1000.0, 0.0, 10)
        assert len(pathway) == 11

    def test_starts_at_baseline(self) -> None:
        pathway = linear_reduction_pathway(1000.0, 0.0, 10)
        assert pathway[0] == pytest.approx(1000.0)

    def test_ends_at_target(self) -> None:
        pathway = linear_reduction_pathway(1000.0, 0.0, 10)
        assert pathway[-1] == pytest.approx(0.0)

    def test_zero_years_raises(self) -> None:
        with pytest.raises(ValueError):
            linear_reduction_pathway(1000.0, 0.0, 0)

    @pytest.mark.parametrize("years", [5, 10, 30])
    def test_monotone_decreasing(self, years: int) -> None:
        pathway = linear_reduction_pathway(1000.0, 0.0, years)
        for i in range(len(pathway) - 1):
            assert pathway[i] >= pathway[i + 1]


class TestCarbonIntensity:
    def test_basic(self) -> None:
        assert carbon_intensity(1000.0, 100.0) == pytest.approx(10.0)

    def test_negative_emissions_raises(self) -> None:
        with pytest.raises(ValueError):
            carbon_intensity(-100.0, 100.0)

    def test_zero_activity_raises(self) -> None:
        with pytest.raises(ValueError):
            carbon_intensity(100.0, 0.0)

    @pytest.mark.parametrize("activity", [1.0, 100.0, 1000.0])
    def test_parametrized(self, activity: float) -> None:
        assert carbon_intensity(1000.0, activity) == pytest.approx(1000.0 / activity)


class TestAnalyseBudget:
    def test_returns_result(self) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 500.0)]
        result = analyse_budget(entries, 1000.0)
        assert isinstance(result, CarbonBudgetResult)

    def test_on_track_when_under_budget(self) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 500.0)]
        result = analyse_budget(entries, 1000.0)
        assert result.on_track is True

    def test_not_on_track_when_over_budget(self) -> None:
        entries = [_entry(ScopeCategory.SCOPE_1, 1500.0)]
        result = analyse_budget(entries, 1000.0)
        assert result.on_track is False

    def test_negative_budget_raises(self) -> None:
        with pytest.raises(ValueError):
            analyse_budget([], -100.0)

    @pytest.mark.parametrize("budget", [500.0, 1000.0, 5000.0])
    def test_budget_remaining(self, budget: float) -> None:
        entries = [_entry(ScopeCategory.SCOPE_2, 300.0)]
        result = analyse_budget(entries, budget)
        assert result.budget_remaining_kg == pytest.approx(budget - 300.0)


class TestCarbonBudgetEdgeCases:
    def test_total_emissions_empty_returns_zero(self) -> None:
        assert total_emissions([]) == 0.0

    def test_emissions_by_scope_all_scopes(self) -> None:
        entries = [
            _entry(ScopeCategory.SCOPE_1, 100.0),
            _entry(ScopeCategory.SCOPE_2, 200.0),
            _entry(ScopeCategory.SCOPE_3, 300.0),
        ]
        by_scope = emissions_by_scope(entries)
        assert by_scope[ScopeCategory.SCOPE_1] == pytest.approx(100.0)
        assert by_scope[ScopeCategory.SCOPE_2] == pytest.approx(200.0)
        assert by_scope[ScopeCategory.SCOPE_3] == pytest.approx(300.0)

    def test_carbon_intensity_positive(self) -> None:
        intensity = carbon_intensity(1000.0, 500.0)
        assert intensity > 0

    def test_carbon_intensity_zero_revenue_raises(self) -> None:
        with pytest.raises(ValueError):
            carbon_intensity(1000.0, 0.0)

    def test_linear_reduction_pathway_decreasing(self) -> None:
        pathway = linear_reduction_pathway(1000.0, 100.0, years=5)
        assert len(pathway) == 6
        for i in range(1, len(pathway)):
            assert pathway[i] <= pathway[i - 1]

    def test_reduction_target_positive(self) -> None:
        target = reduction_target_kg(1000.0, 0.5)
        assert target == pytest.approx(500.0)

    def test_reduction_target_zero_rate_returns_base(self) -> None:
        target = reduction_target_kg(1000.0, 0.0)
        assert target == pytest.approx(1000.0)

    @pytest.mark.parametrize("rate", [0.1, 0.3, 0.5, 0.9])
    def test_higher_rate_lower_target(self, rate: float) -> None:
        targets = [reduction_target_kg(1000.0, r) for r in [0.1, rate]]
        if rate > 0.1:
            assert targets[1] <= targets[0]


class TestCarbonBudgetEdgeCases2:
    def _make_entries(self) -> list:
        from app.carbon_budget import EmissionEntry, ScopeCategory

        return [
            EmissionEntry("electricity", ScopeCategory.SCOPE_2, 100.0),
            EmissionEntry("gas", ScopeCategory.SCOPE_1, 200.0),
            EmissionEntry("travel", ScopeCategory.SCOPE_3, 50.0),
        ]

    def test_analyse_budget_returns_result(self) -> None:
        from app.carbon_budget import analyse_budget

        result = analyse_budget(self._make_entries(), annual_budget_kg=500.0)
        assert hasattr(result, "total_kg_co2e")

    def test_carbon_intensity_positive(self) -> None:
        from app.carbon_budget import carbon_intensity

        intensity = carbon_intensity(1000.0, 500.0)
        assert intensity == pytest.approx(2.0)

    @pytest.mark.parametrize("scope", ["SCOPE_1", "SCOPE_2", "SCOPE_3"])
    def test_emissions_by_scope_non_negative(self, scope: str) -> None:
        from app.carbon_budget import ScopeCategory, emissions_by_scope

        result = emissions_by_scope(self._make_entries(), ScopeCategory[scope])
        assert result >= 0.0

    def test_linear_reduction_pathway_length(self) -> None:
        from app.carbon_budget import linear_reduction_pathway

        pathway = linear_reduction_pathway(1000.0, 0.0, 10)
        assert len(pathway) == 11

    def test_emissions_per_unit_basic(self) -> None:
        from app.carbon_budget import emissions_per_unit

        result = emissions_per_unit(500.0, 100.0)
        assert result == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def _make_entries() -> list[EmissionEntry]:
    return [
        EmissionEntry(category="electricity", scope=ScopeCategory.SCOPE_2, kg_co2e=500.0),
        EmissionEntry(category="gas", scope=ScopeCategory.SCOPE_1, kg_co2e=300.0),
    ]


def test_analyse_budget_to_dict_has_total() -> None:
    result = analyse_budget(_make_entries(), annual_budget_kg=600.0)
    d = result.to_dict()
    assert "total_kg_co2e" in d


def test_analyse_budget_on_track_false_when_over_budget() -> None:
    result = analyse_budget(_make_entries(), annual_budget_kg=600.0)
    assert result.on_track is False


def test_analyse_budget_on_track_true_when_under_budget() -> None:
    result = analyse_budget(_make_entries(), annual_budget_kg=1000.0)
    assert result.on_track is True


def test_net_zero_year_in_future() -> None:
    from app.carbon_budget import net_zero_year

    nzy = net_zero_year(2024, 1000.0, 0.10)
    assert nzy > 2024


def test_scope_breakdown_sums_to_100() -> None:
    from app.carbon_budget import scope_breakdown_percentage

    pct = scope_breakdown_percentage(_make_entries())
    assert sum(pct.values()) == pytest.approx(100.0)
