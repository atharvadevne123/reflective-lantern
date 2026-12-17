"""Extended tests for app.carbon_budget."""
from __future__ import annotations

import pytest

from app.carbon_budget import (
    EmissionEntry,
    ScopeCategory,
    analyse_budget,
    carbon_intensity,
    emissions_by_scope,
    emissions_per_unit,
    reduction_target_kg,
    scope_breakdown_percentage,
    total_emissions,
)


def _entry(scope: ScopeCategory, kg: float) -> EmissionEntry:
    return EmissionEntry(category="test", scope=scope, kg_co2e=kg)


class TestTotalEmissions:
    def test_sum(self):
        entries = [
            _entry(ScopeCategory.SCOPE_1, 100.0),
            _entry(ScopeCategory.SCOPE_2, 200.0),
        ]
        assert total_emissions(entries) == pytest.approx(300.0)

    def test_empty(self):
        assert total_emissions([]) == pytest.approx(0.0)

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            total_emissions([_entry(ScopeCategory.SCOPE_1, -10.0)])


class TestEmissionsByScope:
    def test_all_scopes(self):
        entries = [
            _entry(ScopeCategory.SCOPE_1, 50.0),
            _entry(ScopeCategory.SCOPE_2, 100.0),
            _entry(ScopeCategory.SCOPE_1, 50.0),
        ]
        result = emissions_by_scope(entries)
        assert isinstance(result, dict)
        assert result[ScopeCategory.SCOPE_1] == pytest.approx(100.0)
        assert result[ScopeCategory.SCOPE_2] == pytest.approx(100.0)

    def test_single_scope(self):
        entries = [
            _entry(ScopeCategory.SCOPE_1, 50.0),
            _entry(ScopeCategory.SCOPE_2, 200.0),
        ]
        result = emissions_by_scope(entries, scope=ScopeCategory.SCOPE_2)
        assert result == pytest.approx(200.0)


class TestReductionTargetKg:
    def test_thirty_percent(self):
        result = reduction_target_kg(1000.0, 0.30)
        assert result == pytest.approx(700.0)

    def test_zero_reduction(self):
        result = reduction_target_kg(500.0, 0.0)
        assert result == pytest.approx(500.0)

    def test_full_reduction(self):
        result = reduction_target_kg(500.0, 1.0)
        assert result == pytest.approx(0.0)


class TestCarbonIntensity:
    def test_basic(self):
        result = carbon_intensity(1000.0, activity_unit=100.0)
        assert result == pytest.approx(10.0)

    def test_zero_activity_raises(self):
        with pytest.raises(ValueError):
            carbon_intensity(100.0, activity_unit=0.0)


class TestAnalyseBudget:
    def test_on_track(self):
        entries = [_entry(ScopeCategory.SCOPE_1, 100.0)]
        result = analyse_budget(entries, annual_budget_kg=200.0)
        assert result.on_track is True
        assert result.budget_remaining_kg == pytest.approx(100.0)

    def test_over_budget(self):
        entries = [_entry(ScopeCategory.SCOPE_1, 300.0)]
        result = analyse_budget(entries, annual_budget_kg=200.0)
        assert result.on_track is False

    def test_to_dict_complete(self):
        entries = [_entry(ScopeCategory.SCOPE_2, 50.0)]
        result = analyse_budget(entries, annual_budget_kg=100.0)
        d = result.to_dict()
        assert "total_kg_co2e" in d
        assert "on_track" in d


class TestScopeBreakdownPercentage:
    def test_sums_to_100(self):
        entries = [
            _entry(ScopeCategory.SCOPE_1, 25.0),
            _entry(ScopeCategory.SCOPE_2, 25.0),
            _entry(ScopeCategory.SCOPE_3, 50.0),
        ]
        result = scope_breakdown_percentage(entries)
        assert sum(result.values()) == pytest.approx(100.0)

    def test_single_scope_is_100(self):
        entries = [_entry(ScopeCategory.SCOPE_1, 100.0)]
        result = scope_breakdown_percentage(entries)
        assert result[ScopeCategory.SCOPE_1] == pytest.approx(100.0)


class TestEmissionsPerUnit:
    def test_basic(self):
        assert emissions_per_unit(500.0, 50.0) == pytest.approx(10.0)

    def test_zero_units_raises(self):
        with pytest.raises((ValueError, ZeroDivisionError)):
            emissions_per_unit(100.0, 0.0)
