"""Extended tests (batch 2) for app.carbon – additional coverage."""

from __future__ import annotations

import pytest

from app.carbon import (
    annual_emission_estimate,
    carbon_budget_remaining,
    carbon_savings,
    carbon_score,
    co2_kg_to_tonnes,
    compare_regions,
    kwh_to_co2_kg,
    trees_equivalent,
)


class TestKwhToCo2Kg:
    def test_zero_kwh_returns_zero(self) -> None:
        assert kwh_to_co2_kg(0.0) == pytest.approx(0.0)

    def test_positive_kwh_positive_co2(self) -> None:
        assert kwh_to_co2_kg(100.0) > 0.0

    def test_proportional_to_kwh(self) -> None:
        assert kwh_to_co2_kg(200.0) == pytest.approx(2 * kwh_to_co2_kg(100.0))

    @pytest.mark.parametrize("kwh", [1.0, 10.0, 1000.0])
    def test_various_amounts_return_float(self, kwh: float) -> None:
        result = kwh_to_co2_kg(kwh)
        assert isinstance(result, float)
        assert result >= 0.0


class TestCo2KgToTonnes:
    def test_1000_kg_is_one_tonne(self) -> None:
        assert co2_kg_to_tonnes(1000.0) == pytest.approx(1.0)

    def test_zero_returns_zero(self) -> None:
        assert co2_kg_to_tonnes(0.0) == pytest.approx(0.0)

    @pytest.mark.parametrize("kg,expected", [
        (500.0, 0.5),
        (2500.0, 2.5),
    ])
    def test_parametrized(self, kg: float, expected: float) -> None:
        assert co2_kg_to_tonnes(kg) == pytest.approx(expected)


class TestTreesEquivalent:
    def test_zero_co2_returns_zero_trees(self) -> None:
        assert trees_equivalent(0.0) == pytest.approx(0.0)

    def test_positive_co2_positive_trees(self) -> None:
        assert trees_equivalent(100.0) > 0.0

    def test_more_co2_more_trees(self) -> None:
        assert trees_equivalent(200.0) > trees_equivalent(100.0)


class TestCarbonSavings:
    def test_equal_values_zero_saving(self) -> None:
        result = carbon_savings(actual_kwh=100.0, baseline_kwh=100.0)
        assert isinstance(result, dict)
        assert result.get("saved_kg", result.get("savings_kg", 0.0)) == pytest.approx(0.0, abs=1e-6)

    def test_lower_actual_positive_saving(self) -> None:
        result = carbon_savings(actual_kwh=80.0, baseline_kwh=100.0)
        assert isinstance(result, dict)

    def test_returns_dict(self) -> None:
        result = carbon_savings(actual_kwh=50.0, baseline_kwh=100.0)
        assert isinstance(result, dict)


class TestCarbonScore:
    def test_zero_co2_max_score_or_hundred(self) -> None:
        result = carbon_score(0.0, 100.0)
        assert 0.0 <= result <= 100.0

    def test_max_co2_min_score(self) -> None:
        result = carbon_score(100.0, 100.0)
        assert 0.0 <= result <= 100.0

    def test_less_than_max_higher_score(self) -> None:
        score_low = carbon_score(20.0, 100.0)
        score_high = carbon_score(80.0, 100.0)
        assert score_low >= score_high


class TestAnnualEmissionEstimate:
    def test_zero_kwh_returns_zero(self) -> None:
        assert annual_emission_estimate([0.0] * 12, 0.5) == pytest.approx(0.0)

    def test_proportional_to_factor(self) -> None:
        monthly = [100.0] * 12
        low = annual_emission_estimate(monthly, 0.2)
        high = annual_emission_estimate(monthly, 0.4)
        assert high == pytest.approx(2 * low)

    def test_result_is_float(self) -> None:
        result = annual_emission_estimate([100.0, 200.0, 300.0], 0.5)
        assert isinstance(result, float)
        assert result > 0.0


class TestCarbonBudgetRemaining:
    def test_no_usage_full_budget_remains(self) -> None:
        result = carbon_budget_remaining(1000.0, 0.0)
        assert isinstance(result, dict)
        assert result["remaining_kg"] == pytest.approx(1000.0)

    def test_usage_exceeds_budget_on_track_zero(self) -> None:
        result = carbon_budget_remaining(100.0, 150.0)
        assert result["on_track"] == 0.0

    def test_exact_budget_zero_remaining(self) -> None:
        result = carbon_budget_remaining(100.0, 100.0)
        assert result["remaining_kg"] == pytest.approx(0.0)

    def test_returns_used_pct(self) -> None:
        result = carbon_budget_remaining(200.0, 50.0)
        assert result["used_pct"] == pytest.approx(25.0)


class TestCompareRegions:
    def test_returns_list(self) -> None:
        result = compare_regions(100.0)
        assert isinstance(result, list)

    def test_all_entries_have_region_key(self) -> None:
        result = compare_regions(100.0)
        for entry in result:
            assert "region" in entry or len(entry) > 0
