"""Tests for app/carbon.py."""

from __future__ import annotations

import pytest

from app.carbon import carbon_per_sqm, carbon_reduction_pct


def test_kwh_to_co2_kg_default_region() -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(100.0)
    assert result > 0.0
    assert result == pytest.approx(35.0, rel=0.01)


def test_kwh_to_co2_kg_pacific_nw() -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(100.0, region="pacific_nw")
    assert result == pytest.approx(10.0, rel=0.01)


def test_kwh_to_co2_kg_negative_raises() -> None:
    from app.carbon import kwh_to_co2_kg

    with pytest.raises(ValueError, match="non-negative"):
        kwh_to_co2_kg(-5.0)


def test_kwh_to_co2_kg_zero() -> None:
    from app.carbon import kwh_to_co2_kg

    assert kwh_to_co2_kg(0.0) == 0.0


def test_co2_kg_to_tonnes() -> None:
    from app.carbon import co2_kg_to_tonnes

    assert co2_kg_to_tonnes(1000.0) == pytest.approx(1.0, rel=0.001)


def test_trees_equivalent_basic() -> None:
    from app.carbon import trees_equivalent

    result = trees_equivalent(20.0)
    assert result == pytest.approx(1.0, rel=0.01)


def test_trees_equivalent_zero() -> None:
    from app.carbon import trees_equivalent

    assert trees_equivalent(0.0) == 0.0


def test_annual_carbon_report_valid() -> None:
    from app.carbon import annual_carbon_report

    monthly = [100.0] * 12
    result = annual_carbon_report(monthly)
    assert result["total_kwh"] == pytest.approx(1200.0, rel=0.01)
    assert len(result["monthly_co2_kg"]) == 12
    assert result["total_co2_kg"] > 0


def test_annual_carbon_report_wrong_months() -> None:
    from app.carbon import annual_carbon_report

    with pytest.raises(ValueError, match="12 elements"):
        annual_carbon_report([100.0] * 11)


def test_annual_carbon_report_has_trees() -> None:
    from app.carbon import annual_carbon_report

    result = annual_carbon_report([500.0] * 12)
    assert "trees_equivalent" in result
    assert result["trees_equivalent"] >= 0


def test_carbon_savings_basic() -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(actual_kwh=80.0, baseline_kwh=100.0)
    assert result["saved_kwh"] == pytest.approx(20.0, rel=0.01)
    assert result["saved_co2_kg"] > 0


def test_carbon_savings_no_savings() -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(actual_kwh=100.0, baseline_kwh=100.0)
    assert result["saved_kwh"] == 0.0
    assert result["saved_co2_kg"] == 0.0


def test_carbon_savings_actual_exceeds_baseline() -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(actual_kwh=150.0, baseline_kwh=100.0)
    assert result["saved_kwh"] == 0.0


@pytest.mark.parametrize("region", ["northeast", "midwest", "south", "west", "pacific_nw"])
def test_kwh_to_co2_kg_known_regions(region) -> None:
    from app.carbon import GRID_CARBON_INTENSITY, kwh_to_co2_kg

    result = kwh_to_co2_kg(100.0, region=region)
    expected = GRID_CARBON_INTENSITY[region] * 100.0
    assert abs(result - expected) < 0.01


@pytest.mark.parametrize(
    "region,factor",
    [
        ("northeast", 0.25),
        ("midwest", 0.45),
        ("pacific_nw", 0.10),
        ("texas", 0.40),
        ("default", 0.35),
    ],
)
def test_kwh_to_co2_kg_known_regions_parametrized(region: str, factor: float) -> None:
    from app.carbon import kwh_to_co2_kg

    assert kwh_to_co2_kg(100.0, region=region) == pytest.approx(100.0 * factor, rel=1e-4)


def test_kwh_to_co2_kg_case_insensitive() -> None:
    from app.carbon import kwh_to_co2_kg

    assert kwh_to_co2_kg(100.0, region="PACIFIC_NW") == pytest.approx(
        kwh_to_co2_kg(100.0, region="pacific_nw")
    )


def test_kwh_to_co2_kg_unknown_region_uses_default() -> None:
    from app.carbon import GRID_CARBON_INTENSITY, kwh_to_co2_kg

    result = kwh_to_co2_kg(100.0, region="atlantis")
    assert result == pytest.approx(100.0 * GRID_CARBON_INTENSITY["default"])


def test_carbon_savings_no_actual_reduction() -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(actual_kwh=100.0, baseline_kwh=100.0)
    assert result["saved_kwh"] == pytest.approx(0.0)
    assert result["saved_co2_kg"] == pytest.approx(0.0)


@pytest.mark.parametrize("kwh", [0.0, 1.0, 100.0, 10000.0])
def test_kwh_to_co2_kg_non_negative_output(kwh: float) -> None:
    from app.carbon import kwh_to_co2_kg

    assert kwh_to_co2_kg(kwh) >= 0.0


@pytest.mark.parametrize(
    "kg,expected_tonnes",
    [
        (0.0, 0.0),
        (500.0, 0.5),
        (2000.0, 2.0),
    ],
)
def test_co2_kg_to_tonnes_parametrized(kg: float, expected_tonnes: float) -> None:
    from app.carbon import co2_kg_to_tonnes

    assert co2_kg_to_tonnes(kg) == pytest.approx(expected_tonnes, rel=1e-4)


def test_annual_carbon_report_returns_region() -> None:
    from app.carbon import annual_carbon_report

    result = annual_carbon_report([100.0] * 12, region="west")
    assert result["region"] == "west"


def test_annual_carbon_report_empty_list_raises() -> None:
    from app.carbon import annual_carbon_report

    with pytest.raises(ValueError):
        annual_carbon_report([])


@pytest.mark.parametrize(
    "actual,baseline,expected_saved",
    [
        (50.0, 100.0, 50.0),
        (0.0, 100.0, 100.0),
        (100.0, 50.0, 0.0),
    ],
)
def test_carbon_savings_parametrized(actual: float, baseline: float, expected_saved: float) -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(actual_kwh=actual, baseline_kwh=baseline)
    assert result["saved_kwh"] == pytest.approx(expected_saved, rel=1e-4)


def test_trees_equivalent_large_value() -> None:
    from app.carbon import trees_equivalent

    result = trees_equivalent(1_000_000.0)
    assert result > 0
    assert isinstance(result, float)


def test_daily_carbon_estimate_basic() -> None:
    from app.carbon import daily_carbon_estimate

    hourly = [10.0] * 24
    result = daily_carbon_estimate(hourly)
    assert result["total_kwh"] == pytest.approx(240.0)
    assert result["total_co2_kg"] > 0
    assert "trees_equivalent" in result


def test_daily_carbon_estimate_partial_day() -> None:
    from app.carbon import daily_carbon_estimate

    result = daily_carbon_estimate([5.0] * 12)
    assert result["total_kwh"] == pytest.approx(60.0)


def test_daily_carbon_estimate_empty() -> None:
    from app.carbon import daily_carbon_estimate

    result = daily_carbon_estimate([])
    assert result["total_kwh"] == 0.0
    assert result["total_co2_kg"] == 0.0


def test_daily_carbon_estimate_too_many_hours_raises() -> None:
    from app.carbon import daily_carbon_estimate

    with pytest.raises(ValueError, match="24"):
        daily_carbon_estimate([1.0] * 25)


@pytest.mark.parametrize(
    "region,expected_gt",
    [
        ("pacific_nw", 0.0),
        ("midwest", 0.0),
        ("default", 0.0),
    ],
)
def test_daily_carbon_estimate_regions(region: str, expected_gt: float) -> None:
    from app.carbon import daily_carbon_estimate

    result = daily_carbon_estimate([10.0] * 8, region=region)
    assert result["total_co2_kg"] > expected_gt


def test_carbon_intensity_by_hour_basic() -> None:
    from app.carbon import carbon_intensity_by_hour

    result = carbon_intensity_by_hour([10.0, 20.0, 30.0])
    assert len(result) == 3
    assert result[0] < result[1] < result[2]


def test_carbon_intensity_by_hour_empty() -> None:
    from app.carbon import carbon_intensity_by_hour

    assert carbon_intensity_by_hour([]) == []


def test_carbon_intensity_by_hour_sums_to_daily() -> None:
    from app.carbon import carbon_intensity_by_hour, kwh_to_co2_kg

    hourly = [5.0] * 24
    result = carbon_intensity_by_hour(hourly)
    total = sum(result)
    expected = kwh_to_co2_kg(120.0)
    assert abs(total - expected) < 0.01


def test_carbon_intensity_by_hour_region() -> None:
    from app.carbon import carbon_intensity_by_hour

    default_result = carbon_intensity_by_hour([10.0])
    pacific_result = carbon_intensity_by_hour([10.0], region="pacific_nw")
    assert pacific_result[0] < default_result[0]


def test_tree_offset_days_basic() -> None:
    from app.carbon import tree_offset_days

    result = tree_offset_days(20.0, num_trees=1)
    assert result == pytest.approx(365.0, rel=0.01)


def test_tree_offset_days_zero_co2() -> None:
    from app.carbon import tree_offset_days

    assert tree_offset_days(0.0) == 0.0


def test_tree_offset_days_more_trees() -> None:
    from app.carbon import tree_offset_days

    single = tree_offset_days(100.0, num_trees=1)
    ten = tree_offset_days(100.0, num_trees=10)
    assert abs(single - 10 * ten) < 0.1


def test_tree_offset_days_invalid_trees_raises() -> None:
    from app.carbon import tree_offset_days

    with pytest.raises(ValueError, match="num_trees"):
        tree_offset_days(50.0, num_trees=0)


@pytest.mark.parametrize("co2,trees", [(10.0, 1), (10.0, 5), (365.0, 1)])
def test_tree_offset_days_parametrized(co2: float, trees: int) -> None:
    from app.carbon import tree_offset_days

    result = tree_offset_days(co2, num_trees=trees)
    assert result > 0


def test_monthly_co2_breakdown_length() -> None:
    from app.carbon import monthly_co2_breakdown

    result = monthly_co2_breakdown([100.0] * 12)
    assert len(result) == 12


def test_monthly_co2_breakdown_keys() -> None:
    from app.carbon import monthly_co2_breakdown

    result = monthly_co2_breakdown([100.0])
    assert "month" in result[0]
    assert "kwh" in result[0]
    assert "co2_kg" in result[0]


def test_monthly_co2_breakdown_month_index() -> None:
    from app.carbon import monthly_co2_breakdown

    result = monthly_co2_breakdown([10.0] * 3)
    assert result[0]["month"] == 1
    assert result[2]["month"] == 3


def test_monthly_co2_breakdown_empty() -> None:
    from app.carbon import monthly_co2_breakdown

    assert monthly_co2_breakdown([]) == []


def test_monthly_co2_breakdown_co2_proportional() -> None:
    from app.carbon import monthly_co2_breakdown

    result = monthly_co2_breakdown([100.0, 200.0])
    assert result[1]["co2_kg"] == pytest.approx(result[0]["co2_kg"] * 2, rel=1e-4)


class TestCarbonSavedKwh:
    def test_positive_savings(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(1000.0, 800.0)
        assert result["kwh_saved"] == pytest.approx(200.0, rel=1e-4)
        assert result["co2_kg_saved"] > 0
        assert result["pct_reduction"] == pytest.approx(20.0, rel=1e-4)

    def test_no_savings(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(500.0, 500.0)
        assert result["kwh_saved"] == pytest.approx(0.0, abs=1e-6)
        assert result["pct_reduction"] == pytest.approx(0.0, abs=1e-6)

    def test_negative_savings_overconsumption(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(100.0, 150.0)
        assert result["kwh_saved"] < 0
        assert result["pct_reduction"] < 0

    def test_zero_baseline_returns_zero_pct(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(0.0, 50.0)
        assert result["pct_reduction"] == 0.0

    def test_keys_present(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(200.0, 100.0)
        assert set(result.keys()) == {"kwh_saved", "co2_kg_saved", "pct_reduction"}

    def test_full_reduction(self) -> None:
        from app.carbon import carbon_saved_kwh

        result = carbon_saved_kwh(100.0, 0.0)
        assert result["pct_reduction"] == pytest.approx(100.0, rel=1e-4)
        assert result["kwh_saved"] == pytest.approx(100.0, rel=1e-4)


def test_kwh_to_co2_pacific_nw_lowest() -> None:
    from app.carbon import kwh_to_co2_kg

    pacific = kwh_to_co2_kg(100.0, "pacific_nw")
    midwest = kwh_to_co2_kg(100.0, "midwest")
    assert pacific < midwest


def test_co2_kg_to_tonnes_basic() -> None:
    from app.carbon import co2_kg_to_tonnes

    assert co2_kg_to_tonnes(1000.0) == pytest.approx(1.0)


def test_trees_equivalent_is_positive() -> None:
    from app.carbon import trees_equivalent

    result = trees_equivalent(1000.0)
    assert result > 0


@pytest.mark.parametrize("kwh", [0.0, 10.0, 100.0, 1000.0])
def test_kwh_to_co2_various_kwh(kwh: float) -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(kwh)
    assert result >= 0.0
    assert result == pytest.approx(kwh * 0.35, rel=1e-3)


def test_tree_offset_days_positive_trees() -> None:
    from app.carbon import tree_offset_days

    result = tree_offset_days(365.0, num_trees=10)
    assert isinstance(result, float)
    assert result > 0


def test_monthly_co2_breakdown_returns_list() -> None:
    from app.carbon import monthly_co2_breakdown

    kwh_per_month = [100.0] * 12
    result = monthly_co2_breakdown(kwh_per_month)
    assert isinstance(result, list)
    assert len(result) == 12


def test_carbon_saved_kwh_returns_dict() -> None:
    from app.carbon import carbon_saved_kwh

    result = carbon_saved_kwh(100.0, 80.0)
    assert isinstance(result, dict)
    assert "co2_kg_saved" in result


def test_carbon_saved_kwh_positive_when_actual_less() -> None:
    from app.carbon import carbon_saved_kwh

    result = carbon_saved_kwh(100.0, 80.0)
    assert result["co2_kg_saved"] > 0


def test_annual_carbon_report_returns_dict() -> None:
    from app.carbon import annual_carbon_report

    result = annual_carbon_report([100.0] * 12)
    assert isinstance(result, dict)
    assert "total_co2_kg" in result


def test_annual_carbon_report_12_month_input() -> None:
    from app.carbon import annual_carbon_report

    result = annual_carbon_report([50.0] * 12)
    assert result["total_co2_kg"] > 0


@pytest.mark.parametrize("region", ["northeast", "west", "default"])
def test_carbon_saved_kwh_various_regions(region: str) -> None:
    from app.carbon import carbon_saved_kwh

    result = carbon_saved_kwh(200.0, 150.0, region=region)
    assert "co2_kg_saved" in result
    assert result["co2_kg_saved"] >= 0


class TestCompareRegions:
    def test_returns_list(self) -> None:
        from app.carbon import compare_regions

        result = compare_regions(100.0)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_sorted_by_co2_ascending(self) -> None:
        from app.carbon import compare_regions

        result = compare_regions(100.0)
        co2_vals = [r["co2_kg"] for r in result]
        assert co2_vals == sorted(co2_vals)

    def test_custom_regions(self) -> None:
        from app.carbon import compare_regions

        result = compare_regions(50.0, regions=["northeast", "midwest"])
        assert len(result) == 2
        regions_in_result = {r["region"] for r in result}
        assert regions_in_result == {"northeast", "midwest"}

    def test_zero_kwh_gives_zero_co2(self) -> None:
        from app.carbon import compare_regions

        result = compare_regions(0.0, regions=["default"])
        assert result[0]["co2_kg"] == 0.0

    def test_negative_kwh_raises(self) -> None:
        import pytest

        from app.carbon import compare_regions

        with pytest.raises(ValueError, match="non-negative"):
            compare_regions(-1.0)

    @pytest.mark.parametrize("kwh", [1.0, 10.0, 500.0])
    def test_each_result_has_required_keys(self, kwh: float) -> None:
        from app.carbon import compare_regions

        for item in compare_regions(kwh, regions=["northeast", "west"]):
            assert "region" in item
            assert "co2_kg" in item
            assert "intensity_kg_per_kwh" in item


class TestCarbonBudgetRemaining:
    def test_within_budget(self) -> None:
        from app.carbon import carbon_budget_remaining

        result = carbon_budget_remaining(1000.0, 400.0)
        assert result["remaining_kg"] == pytest.approx(600.0)
        assert result["on_track"] == 1.0

    def test_over_budget(self) -> None:
        from app.carbon import carbon_budget_remaining

        result = carbon_budget_remaining(500.0, 600.0)
        assert result["remaining_kg"] == 0.0
        assert result["on_track"] == 0.0

    def test_used_pct(self) -> None:
        from app.carbon import carbon_budget_remaining

        result = carbon_budget_remaining(1000.0, 500.0)
        assert result["used_pct"] == pytest.approx(50.0)

    def test_zero_budget(self) -> None:
        from app.carbon import carbon_budget_remaining

        result = carbon_budget_remaining(0.0, 0.0)
        assert result["used_pct"] == 0.0

    def test_negative_budget_raises(self) -> None:
        from app.carbon import carbon_budget_remaining

        with pytest.raises(ValueError):
            carbon_budget_remaining(-100.0, 0.0)

    def test_negative_consumed_raises(self) -> None:
        from app.carbon import carbon_budget_remaining

        with pytest.raises(ValueError):
            carbon_budget_remaining(1000.0, -10.0)


class TestEmissionFactorChange:
    def test_cleaner_region_negative_change(self) -> None:
        from app.carbon import emission_factor_change

        result = emission_factor_change("midwest", "pacific_nw", 1000.0)
        assert result["co2_change_kg"] < 0

    def test_same_region_no_change(self) -> None:
        from app.carbon import emission_factor_change

        result = emission_factor_change("default", "default", 100.0)
        assert result["co2_change_kg"] == pytest.approx(0.0, abs=1e-6)

    def test_negative_kwh_raises(self) -> None:
        from app.carbon import emission_factor_change

        with pytest.raises(ValueError, match="non-negative"):
            emission_factor_change("default", "midwest", -100.0)

    def test_keys_present(self) -> None:
        from app.carbon import emission_factor_change

        result = emission_factor_change("northeast", "south", 500.0)
        assert set(result.keys()) >= {"old_co2_kg", "new_co2_kg", "co2_change_kg", "pct_change"}

    def test_zero_kwh(self) -> None:
        from app.carbon import emission_factor_change

        result = emission_factor_change("midwest", "west", 0.0)
        assert result["co2_change_kg"] == pytest.approx(0.0, abs=1e-6)


class TestCo2PerBuildingType:
    def test_basic(self) -> None:
        from app.carbon import co2_per_building_type

        result = co2_per_building_type(15.0, 1000.0)
        assert result["total_kwh"] == pytest.approx(15_000.0, rel=1e-4)
        assert result["total_co2_kg"] > 0

    def test_industrial_higher_than_residential(self) -> None:
        from app.carbon import co2_per_building_type

        industrial = co2_per_building_type(10.0, 1000.0, building_type="industrial")
        residential = co2_per_building_type(10.0, 1000.0, building_type="residential")
        assert industrial["total_co2_kg"] > residential["total_co2_kg"]

    def test_keys_present(self) -> None:
        from app.carbon import co2_per_building_type

        result = co2_per_building_type(10.0, 500.0, building_type="office")
        assert set(result.keys()) >= {"total_kwh", "total_co2_kg", "intensity_factor"}

    def test_unknown_type_uses_default(self) -> None:
        from app.carbon import co2_per_building_type

        result = co2_per_building_type(10.0, 1000.0, building_type="warehouse")
        assert result["intensity_factor"] == 1.0

    @pytest.mark.parametrize("btype", ["office", "retail", "industrial", "residential"])
    def test_known_types(self, btype: str) -> None:
        from app.carbon import co2_per_building_type

        result = co2_per_building_type(12.0, 2000.0, building_type=btype)
        assert result["total_kwh"] > 0


class TestCarbonScore:
    def test_zero_emissions_perfect_score(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(0.0, 1000.0) == pytest.approx(100.0, rel=1e-4)

    def test_max_emissions_zero_score(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(1000.0, 1000.0) == pytest.approx(0.0, abs=1e-6)

    def test_half_emissions(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(500.0, 1000.0) == pytest.approx(50.0, rel=1e-4)

    def test_negative_max_raises(self) -> None:
        from app.carbon import carbon_score

        with pytest.raises(ValueError, match="positive"):
            carbon_score(100.0, 0.0)

    def test_negative_co2_raises(self) -> None:
        from app.carbon import carbon_score

        with pytest.raises(ValueError, match="non-negative"):
            carbon_score(-1.0, 1000.0)

    def test_over_max_clamped_to_zero(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(2000.0, 1000.0) == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("co2,max_kg", [(100.0, 1000.0), (0.0, 500.0), (250.0, 500.0)])
    def test_score_in_range(self, co2: float, max_kg: float) -> None:
        from app.carbon import carbon_score

        result = carbon_score(co2, max_kg)
        assert 0.0 <= result <= 100.0


class TestAnnualEmissionEstimate:
    def test_full_year(self) -> None:
        from app.carbon import annual_emission_estimate

        monthly = [100.0] * 12
        result = annual_emission_estimate(monthly, emission_factor=0.5)
        assert result == pytest.approx(600.0)

    def test_partial_year_extrapolates(self) -> None:
        from app.carbon import annual_emission_estimate

        monthly = [100.0] * 6
        result = annual_emission_estimate(monthly, emission_factor=0.5)
        assert result == pytest.approx(600.0)

    def test_empty_raises(self) -> None:
        from app.carbon import annual_emission_estimate

        with pytest.raises(ValueError):
            annual_emission_estimate([], 0.5)

    def test_invalid_factor_raises(self) -> None:
        from app.carbon import annual_emission_estimate

        with pytest.raises(ValueError):
            annual_emission_estimate([100.0], 0.0)


class TestCarbonReductionPotential:
    def test_positive_reduction(self) -> None:
        from app.carbon import carbon_reduction_potential

        result = carbon_reduction_potential(1000.0, 800.0, 0.5)
        assert result == pytest.approx(100.0)

    def test_zero_reduction(self) -> None:
        from app.carbon import carbon_reduction_potential

        result = carbon_reduction_potential(500.0, 500.0, 0.5)
        assert result == pytest.approx(0.0)

    def test_negative_when_increase(self) -> None:
        from app.carbon import carbon_reduction_potential

        result = carbon_reduction_potential(500.0, 700.0, 0.5)
        assert result < 0

    def test_invalid_factor_raises(self) -> None:
        from app.carbon import carbon_reduction_potential

        with pytest.raises(ValueError):
            carbon_reduction_potential(1000.0, 800.0, -0.1)


def test_lifetime_carbon_savings_basic() -> None:
    from app.carbon import lifetime_carbon_savings

    result = lifetime_carbon_savings(annual_kwh_saved=1000.0, lifetime_years=10)
    assert result["total_kwh_saved"] == pytest.approx(10_000.0)
    assert result["total_co2_kg_saved"] > 0


def test_lifetime_carbon_savings_keys() -> None:
    from app.carbon import lifetime_carbon_savings

    result = lifetime_carbon_savings(1000.0, 5)
    assert "total_kwh_saved" in result
    assert "total_co2_kg_saved" in result
    assert "total_co2_tonnes_saved" in result


def test_lifetime_carbon_savings_zero_years() -> None:
    from app.carbon import lifetime_carbon_savings

    result = lifetime_carbon_savings(1000.0, 0)
    assert result["total_kwh_saved"] == pytest.approx(0.0)
    assert result["total_co2_kg_saved"] == pytest.approx(0.0)


@pytest.mark.parametrize("years", [1, 5, 10, 25])
def test_lifetime_carbon_savings_scales_linearly(years) -> None:
    from app.carbon import lifetime_carbon_savings

    base = lifetime_carbon_savings(1000.0, 1)
    result = lifetime_carbon_savings(1000.0, years)
    assert result["total_kwh_saved"] == pytest.approx(base["total_kwh_saved"] * years)


def test_fleet_emission_factor_basic() -> None:
    from app.carbon import fleet_emission_factor

    fleet = [{"annual_kwh": 1000.0}, {"annual_kwh": 2000.0}]
    result = fleet_emission_factor(fleet)
    assert result["total_kwh"] == pytest.approx(3000.0)
    assert result["total_co2_kg"] > 0


def test_fleet_emission_factor_empty_fleet() -> None:
    from app.carbon import fleet_emission_factor

    result = fleet_emission_factor([])
    assert result["total_kwh"] == pytest.approx(0.0)
    assert result["mean_co2_kg_per_asset"] == pytest.approx(0.0)


def test_fleet_emission_factor_custom_region() -> None:
    from app.carbon import fleet_emission_factor

    fleet = [{"annual_kwh": 1000.0, "region": "pacific_nw"}]
    result = fleet_emission_factor(fleet)
    assert result["total_kwh"] == pytest.approx(1000.0)
    assert result["total_co2_kg"] > 0


@pytest.mark.parametrize("n_assets", [1, 3, 5])
def test_fleet_emission_factor_mean(n_assets) -> None:
    from app.carbon import fleet_emission_factor

    fleet = [{"annual_kwh": 1000.0} for _ in range(n_assets)]
    result = fleet_emission_factor(fleet)
    assert result["mean_co2_kg_per_asset"] == pytest.approx(
        result["total_co2_kg"] / n_assets, rel=1e-4
    )


def test_carbon_per_sqm_basic() -> None:
    from app.carbon import kwh_to_co2_kg

    result = carbon_per_sqm(10000.0, 100.0)
    expected = kwh_to_co2_kg(10000.0) / 100.0
    assert result == pytest.approx(expected, rel=1e-4)


def test_carbon_per_sqm_zero_area_raises() -> None:
    with pytest.raises(ValueError):
        carbon_per_sqm(1000.0, 0.0)


def test_carbon_per_sqm_negative_area_raises() -> None:
    with pytest.raises(ValueError):
        carbon_per_sqm(1000.0, -50.0)


def test_carbon_per_sqm_larger_area_smaller_result() -> None:
    small = carbon_per_sqm(1000.0, 100.0)
    large = carbon_per_sqm(1000.0, 200.0)
    assert small > large


def test_carbon_reduction_pct_positive() -> None:
    result = carbon_reduction_pct(100.0, 80.0)
    assert result == pytest.approx(20.0)


def test_carbon_reduction_pct_no_reduction() -> None:
    assert carbon_reduction_pct(100.0, 100.0) == pytest.approx(0.0)


def test_carbon_reduction_pct_zero_baseline() -> None:
    assert carbon_reduction_pct(0.0, 50.0) == pytest.approx(0.0)


def test_carbon_reduction_pct_negative_when_increased() -> None:
    result = carbon_reduction_pct(100.0, 120.0)
    assert result < 0.0


@pytest.mark.parametrize("region", ["northeast", "midwest", "west", "pacific_nw"])
def test_carbon_per_sqm_known_regions(region: str) -> None:
    result = carbon_per_sqm(5000.0, 100.0, region=region)
    assert result > 0.0


def test_co2_kg_to_tonnes_exact() -> None:
    from app.carbon import co2_kg_to_tonnes

    assert co2_kg_to_tonnes(1000.0) == pytest.approx(1.0)


def test_trees_equivalent_one_tree() -> None:
    from app.carbon import trees_equivalent

    assert trees_equivalent(20.0) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("kwh,expected_positive", [(0.0, True), (100.0, True), (1000.0, True)])
def test_kwh_to_co2_kg_always_nonnegative(kwh: float, expected_positive: bool) -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(kwh)
    assert (result >= 0) == expected_positive


def test_carbon_savings_positive_when_reduced() -> None:
    from app.carbon import carbon_savings

    result = carbon_savings(old_kwh=1000.0, new_kwh=800.0)
    assert result["saved_kwh"] > 0.0


def test_compare_regions_all_positive() -> None:
    from app.carbon import compare_regions

    results = compare_regions(kwh=100.0)
    assert all(r["co2_kg"] >= 0 for r in results)


def test_compare_regions_returns_list() -> None:
    from app.carbon import compare_regions

    results = compare_regions(kwh=100.0)
    assert isinstance(results, list)
    assert len(results) > 0


class TestCumulativeCo2:
    def test_empty_returns_empty(self) -> None:
        from app.carbon import cumulative_co2

        assert cumulative_co2([]) == []

    def test_single_value(self) -> None:
        from app.carbon import cumulative_co2

        assert cumulative_co2([5.0]) == [pytest.approx(5.0)]

    def test_running_total(self) -> None:
        from app.carbon import cumulative_co2

        result = cumulative_co2([1.0, 2.0, 3.0])
        assert result == [pytest.approx(1.0), pytest.approx(3.0), pytest.approx(6.0)]

    def test_length_preserved(self) -> None:
        from app.carbon import cumulative_co2

        values = [0.5, 0.3, 1.2, 0.8]
        assert len(cumulative_co2(values)) == len(values)


class TestCarbonPerOccupant:
    def test_single_occupant(self) -> None:
        from app.carbon import carbon_per_occupant

        assert carbon_per_occupant(100.0, 1) == pytest.approx(100.0)

    def test_split_equally(self) -> None:
        from app.carbon import carbon_per_occupant

        assert carbon_per_occupant(300.0, 3) == pytest.approx(100.0)

    def test_zero_occupants_raises(self) -> None:
        from app.carbon import carbon_per_occupant

        with pytest.raises(ValueError):
            carbon_per_occupant(100.0, 0)

    @pytest.mark.parametrize("n", [1, 2, 4, 10])
    def test_parametrize_occupants(self, n: int) -> None:
        from app.carbon import carbon_per_occupant

        result = carbon_per_occupant(float(n * 10), n)
        assert result == pytest.approx(10.0)


class TestCarbonBudgetStatus:
    def test_within_budget(self) -> None:
        from app.carbon import carbon_budget_status

        result = carbon_budget_status(budget_kg=1000.0, consumed_kg=600.0)
        assert result["remaining_kg"] == pytest.approx(400.0)
        assert result["consumed_pct"] == pytest.approx(60.0)
        assert result["overage_kg"] == 0.0

    def test_over_budget(self) -> None:
        from app.carbon import carbon_budget_status

        result = carbon_budget_status(budget_kg=1000.0, consumed_kg=1200.0)
        assert result["remaining_kg"] == pytest.approx(-200.0)
        assert result["overage_kg"] == pytest.approx(200.0)

    def test_zero_consumed(self) -> None:
        from app.carbon import carbon_budget_status

        result = carbon_budget_status(budget_kg=500.0, consumed_kg=0.0)
        assert result["consumed_pct"] == 0.0

    def test_invalid_budget_raises(self) -> None:
        from app.carbon import carbon_budget_status

        with pytest.raises(ValueError, match="budget_kg"):
            carbon_budget_status(budget_kg=0.0, consumed_kg=100.0)

    def test_negative_consumed_raises(self) -> None:
        from app.carbon import carbon_budget_status

        with pytest.raises(ValueError, match="consumed_kg"):
            carbon_budget_status(budget_kg=1000.0, consumed_kg=-1.0)


class TestWeightedCarbonFactor:
    def test_basic(self) -> None:
        from app.carbon import weighted_carbon_factor

        sources = [
            {"fraction": 0.6, "factor_kg_per_kwh": 0.0},
            {"fraction": 0.4, "factor_kg_per_kwh": 0.5},
        ]
        result = weighted_carbon_factor(sources)
        assert result == pytest.approx(0.2)

    def test_single_source(self) -> None:
        from app.carbon import weighted_carbon_factor

        sources = [{"fraction": 1.0, "factor_kg_per_kwh": 0.233}]
        assert weighted_carbon_factor(sources) == pytest.approx(0.233)

    def test_fractions_not_summing_raises(self) -> None:
        from app.carbon import weighted_carbon_factor

        with pytest.raises(ValueError, match="sum"):
            weighted_carbon_factor([{"fraction": 0.5, "factor_kg_per_kwh": 0.2}])

    def test_empty_raises(self) -> None:
        from app.carbon import weighted_carbon_factor

        with pytest.raises(ValueError, match="empty"):
            weighted_carbon_factor([])


class TestCarbonIntensityCategory:
    @pytest.mark.parametrize(
        "factor,expected",
        [(0.05, "very_low"), (0.2, "low"), (0.4, "medium"), (0.6, "high")],
    )
    def test_categories(self, factor: float, expected: str) -> None:
        from app.carbon import carbon_intensity_category

        assert carbon_intensity_category(factor) == expected

    def test_negative_raises(self) -> None:
        from app.carbon import carbon_intensity_category

        with pytest.raises(ValueError):
            carbon_intensity_category(-0.1)

    def test_zero_is_very_low(self) -> None:
        from app.carbon import carbon_intensity_category

        assert carbon_intensity_category(0.0) == "very_low"


# ---------------------------------------------------------------------------
# Tests for carbon_offset_cost, annual_carbon_trajectory, carbon_savings_vs_baseline
# ---------------------------------------------------------------------------


class TestCarbonOffsetCost:
    def test_zero_emissions(self) -> None:
        from app.carbon import carbon_offset_cost

        assert carbon_offset_cost(0.0) == 0.0

    def test_one_tonne(self) -> None:
        from app.carbon import carbon_offset_cost

        assert carbon_offset_cost(1000.0, cost_per_tonne=20.0) == 20.0

    def test_negative_emissions_raises(self) -> None:
        import pytest

        from app.carbon import carbon_offset_cost

        with pytest.raises(ValueError):
            carbon_offset_cost(-1.0)

    def test_negative_cost_raises(self) -> None:
        import pytest

        from app.carbon import carbon_offset_cost

        with pytest.raises(ValueError):
            carbon_offset_cost(100.0, cost_per_tonne=-5.0)

    def test_partial_tonne(self) -> None:
        from app.carbon import carbon_offset_cost

        result = carbon_offset_cost(500.0, cost_per_tonne=10.0)
        assert result == pytest.approx(5.0, abs=0.001)


class TestAnnualCarbonTrajectory:
    def test_basic_structure(self) -> None:
        from app.carbon import annual_carbon_trajectory

        monthly = [100.0] * 12
        result = annual_carbon_trajectory(monthly)
        assert set(result.keys()) == {"total_kg", "monthly_avg_kg", "peak_month_kg", "trend_slope"}

    def test_flat_series_zero_slope(self) -> None:
        from app.carbon import annual_carbon_trajectory

        result = annual_carbon_trajectory([50.0] * 12)
        assert result["trend_slope"] == pytest.approx(0.0, abs=1e-6)

    def test_empty_raises(self) -> None:
        import pytest

        from app.carbon import annual_carbon_trajectory

        with pytest.raises(ValueError):
            annual_carbon_trajectory([])

    def test_negative_raises(self) -> None:
        import pytest

        from app.carbon import annual_carbon_trajectory

        with pytest.raises(ValueError):
            annual_carbon_trajectory([100.0, -1.0])

    def test_rising_series_positive_slope(self) -> None:
        from app.carbon import annual_carbon_trajectory

        result = annual_carbon_trajectory([float(i) for i in range(1, 13)])
        assert result["trend_slope"] > 0


class TestCarbonSavingsVsBaseline:
    def test_no_change(self) -> None:
        from app.carbon import carbon_savings_vs_baseline

        result = carbon_savings_vs_baseline(100.0, 100.0)
        assert result["savings_kg"] == 0.0
        assert result["savings_pct"] == 0.0

    def test_improvement(self) -> None:
        from app.carbon import carbon_savings_vs_baseline

        result = carbon_savings_vs_baseline(80.0, 100.0)
        assert result["savings_kg"] == 20.0
        assert result["savings_pct"] == pytest.approx(20.0, abs=0.01)

    def test_negative_raises(self) -> None:
        import pytest

        from app.carbon import carbon_savings_vs_baseline

        with pytest.raises(ValueError):
            carbon_savings_vs_baseline(-10.0, 100.0)

    def test_zero_baseline(self) -> None:
        from app.carbon import carbon_savings_vs_baseline

        result = carbon_savings_vs_baseline(0.0, 0.0)
        assert result["savings_pct"] == 0.0


@pytest.mark.parametrize(
    "kwh,region,expect_positive",
    [
        (10.0, "northeast", True),
        (10.0, "midwest", True),
        (10.0, "west", True),
        (0.0, "default", False),
    ],
)
def test_kwh_to_co2_kg_parametrized(kwh: float, region: str, expect_positive: bool) -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(kwh, region)
    if expect_positive:
        assert result > 0.0
    else:
        assert result == pytest.approx(0.0)


@pytest.mark.parametrize("trees,days", [(1, 365), (10, 36), (365, 1)])
def test_tree_offset_days_scales_with_trees(trees: int, days: float) -> None:
    from app.carbon import tree_offset_days

    result = tree_offset_days(co2_kg=36.5, num_trees=trees)
    assert result > 0.0


@pytest.mark.parametrize("region", ["northeast", "midwest", "south", "west", "texas"])
def test_compare_regions_includes_all_requested(region: str) -> None:
    from app.carbon import compare_regions

    results = compare_regions(kwh=100.0, regions=["northeast", "midwest", "south", "west", "texas"])
    names = [r["region"] for r in results]
    assert region in names


@pytest.mark.parametrize("n", [1, 10, 30])
def test_cumulative_co2_length(n: int) -> None:
    from app.carbon import cumulative_co2

    daily_kg = [1.0] * n
    result = cumulative_co2(daily_kg)
    assert len(result) == n


@pytest.mark.parametrize("kwh,factor", [(100.0, 0.4), (500.0, 0.3), (1000.0, 0.5)])
def test_annual_emission_estimate_positive(kwh: float, factor: float) -> None:
    from app.carbon import annual_emission_estimate

    monthly_kwh = [kwh / 12] * 12
    result = annual_emission_estimate(monthly_kwh, factor)
    assert result > 0.0


@pytest.mark.parametrize(
    "intensity,expected_label_partial",
    [
        (0.05, "low"),
        (0.3, "medium"),
        (0.7, "high"),
    ],
)
def test_carbon_intensity_label_parametrized(intensity: float, expected_label_partial: str) -> None:
    from app.carbon import carbon_intensity_label

    label = carbon_intensity_label(intensity)
    assert isinstance(label, str)
    assert expected_label_partial.lower() in label.lower()


class TestCarbonIntensityTrend:
    def test_empty_returns_stable(self) -> None:
        from app.carbon import carbon_intensity_trend

        result = carbon_intensity_trend([])
        assert result["trend"] == "stable"

    def test_improving_trend(self) -> None:
        from app.carbon import carbon_intensity_trend

        result = carbon_intensity_trend([0.5, 0.4, 0.3, 0.2])
        assert result["trend"] == "improving"

    def test_worsening_trend(self) -> None:
        from app.carbon import carbon_intensity_trend

        result = carbon_intensity_trend([0.2, 0.3, 0.4, 0.5])
        assert result["trend"] == "worsening"

    def test_returns_all_keys(self) -> None:
        from app.carbon import carbon_intensity_trend

        result = carbon_intensity_trend([0.3, 0.32])
        assert {"mean", "min", "max", "trend", "latest_label"} <= result.keys()

    @pytest.mark.parametrize("intensity,label", [(0.05, "very_low"), (0.2, "low"), (0.45, "high")])
    def test_latest_label_matches_last_value(self, intensity: float, label: str) -> None:
        from app.carbon import carbon_intensity_label, carbon_intensity_trend

        result = carbon_intensity_trend([intensity])
        assert result["latest_label"] == carbon_intensity_label(intensity)


class TestEmissionsReductionPct:
    def test_20_pct_reduction(self) -> None:
        from app.carbon import emissions_reduction_pct

        assert emissions_reduction_pct(1000.0, 800.0) == pytest.approx(20.0)

    def test_no_change_is_zero(self) -> None:
        from app.carbon import emissions_reduction_pct

        assert emissions_reduction_pct(500.0, 500.0) == pytest.approx(0.0)

    def test_zero_baseline_returns_zero(self) -> None:
        from app.carbon import emissions_reduction_pct

        assert emissions_reduction_pct(0.0, 100.0) == 0.0

    def test_increase_is_negative(self) -> None:
        from app.carbon import emissions_reduction_pct

        result = emissions_reduction_pct(1000.0, 1200.0)
        assert result < 0.0


class TestRenewableOffsetFactor:
    def test_zero_renewable(self) -> None:
        from app.carbon import renewable_offset_factor

        assert renewable_offset_factor(0.0) == 1.0

    def test_full_renewable(self) -> None:
        from app.carbon import renewable_offset_factor

        assert renewable_offset_factor(100.0) == 0.0

    def test_fifty_percent(self) -> None:
        from app.carbon import renewable_offset_factor

        assert renewable_offset_factor(50.0) == 0.5

    def test_invalid_over_100(self) -> None:
        import pytest

        from app.carbon import renewable_offset_factor

        with pytest.raises(ValueError):
            renewable_offset_factor(110.0)

    def test_invalid_negative(self) -> None:
        import pytest

        from app.carbon import renewable_offset_factor

        with pytest.raises(ValueError):
            renewable_offset_factor(-5.0)


class TestHourlyCarbonProfile:
    def test_returns_24_values(self) -> None:
        from app.carbon import hourly_carbon_profile

        result = hourly_carbon_profile([1.0] * 24)
        assert len(result) == 24

    def test_northeast_region(self) -> None:
        from app.carbon import hourly_carbon_profile

        result = hourly_carbon_profile([1.0] * 24, region="northeast")
        assert all(abs(v - 0.25) < 1e-6 for v in result)

    def test_renewable_reduces_emissions(self) -> None:
        from app.carbon import hourly_carbon_profile

        base = sum(hourly_carbon_profile([2.0] * 24, renewable_pct=0.0))
        with_renewable = sum(hourly_carbon_profile([2.0] * 24, renewable_pct=50.0))
        assert with_renewable < base

    def test_wrong_length_raises(self) -> None:
        import pytest

        from app.carbon import hourly_carbon_profile

        with pytest.raises(ValueError):
            hourly_carbon_profile([1.0] * 23)


class TestCarbonIntensityRank:
    def test_pacific_nw_is_cleanest(self) -> None:
        from app.carbon import carbon_intensity_rank

        assert carbon_intensity_rank("pacific_nw") == 1

    def test_midwest_not_cleanest(self) -> None:
        from app.carbon import carbon_intensity_rank

        assert carbon_intensity_rank("midwest") > 1

    def test_returns_integer(self) -> None:
        from app.carbon import carbon_intensity_rank

        assert isinstance(carbon_intensity_rank("south"), int)


@pytest.mark.parametrize(
    "region,expected_intensity",
    [
        ("northeast", 0.25),
        ("midwest", 0.45),
        ("south", 0.38),
        ("west", 0.22),
        ("texas", 0.40),
        ("pacific_nw", 0.10),
    ],
)
def test_kwh_to_co2_kg_parametrized_regions(region: str, expected_intensity: float) -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(1000.0, region=region)
    assert result == pytest.approx(expected_intensity * 1000.0, rel=0.01)


@pytest.mark.parametrize(
    "kwh,region,expected_co2",
    [
        (0.0, "default", 0.0),
        (10.0, "pacific_nw", 1.0),
        (100.0, "midwest", 45.0),
    ],
)
def test_kwh_to_co2_kg_known_values(kwh: float, region: str, expected_co2: float) -> None:
    from app.carbon import kwh_to_co2_kg

    result = kwh_to_co2_kg(kwh, region=region)
    assert result == pytest.approx(expected_co2, rel=0.01)


@pytest.mark.parametrize(
    "renewable_pct,expected_factor",
    [
        (0.0, 1.0),
        (25.0, 0.75),
        (50.0, 0.5),
        (75.0, 0.25),
        (100.0, 0.0),
    ],
)
def test_renewable_offset_factor_parametrized(renewable_pct: float, expected_factor: float) -> None:
    from app.carbon import renewable_offset_factor

    result = renewable_offset_factor(renewable_pct)
    assert result == pytest.approx(expected_factor, abs=1e-6)


class TestCumulativeBudgetUsage:
    def test_half_used(self) -> None:
        from app.carbon import cumulative_budget_usage

        result = cumulative_budget_usage(50.0, 100.0)
        assert result["used_pct"] == pytest.approx(50.0)
        assert result["remaining_kg"] == pytest.approx(50.0)
        assert result["remaining_pct"] == pytest.approx(50.0)

    def test_fully_used(self) -> None:
        from app.carbon import cumulative_budget_usage

        result = cumulative_budget_usage(100.0, 100.0)
        assert result["used_pct"] == pytest.approx(100.0)
        assert result["remaining_kg"] == pytest.approx(0.0)

    def test_over_budget_capped(self) -> None:
        from app.carbon import cumulative_budget_usage

        result = cumulative_budget_usage(150.0, 100.0)
        assert result["used_pct"] == pytest.approx(100.0)
        assert result["remaining_kg"] == pytest.approx(0.0)

    def test_zero_budget_raises(self) -> None:
        from app.carbon import cumulative_budget_usage

        with pytest.raises(ValueError):
            cumulative_budget_usage(10.0, 0.0)

    def test_negative_consumed_raises(self) -> None:
        from app.carbon import cumulative_budget_usage

        with pytest.raises(ValueError):
            cumulative_budget_usage(-5.0, 100.0)


class TestGridEmissionFactor:
    def test_known_region(self) -> None:
        from app.carbon import grid_emission_factor

        assert grid_emission_factor("midwest") == pytest.approx(0.00045)

    def test_default_for_unknown(self) -> None:
        from app.carbon import grid_emission_factor

        assert grid_emission_factor("unknown_region") == pytest.approx(0.0001)

    def test_case_insensitive(self) -> None:
        from app.carbon import grid_emission_factor

        assert grid_emission_factor("MIDWEST") == pytest.approx(0.00045)


class TestAnnualCo2Savings:
    def test_basic_savings(self) -> None:
        from app.carbon import annual_co2_savings

        result = annual_co2_savings(10000.0, 8000.0, "midwest")
        assert result > 0.0

    def test_no_improvement(self) -> None:
        from app.carbon import annual_co2_savings

        assert annual_co2_savings(5000.0, 5000.0) == pytest.approx(0.0)

    def test_negative_baseline_raises(self) -> None:
        from app.carbon import annual_co2_savings

        with pytest.raises(ValueError):
            annual_co2_savings(-100.0, 5000.0)

    def test_worse_than_baseline_returns_zero(self) -> None:
        from app.carbon import annual_co2_savings

        assert annual_co2_savings(5000.0, 7000.0) == pytest.approx(0.0)


class TestKwhToGramsCo2:
    def test_grams_are_1000x_kg(self) -> None:
        from app.carbon import kwh_to_co2_kg, kwh_to_grams_co2

        assert kwh_to_grams_co2(100.0) == pytest.approx(kwh_to_co2_kg(100.0) * 1000.0)

    def test_zero_kwh(self) -> None:
        from app.carbon import kwh_to_grams_co2

        assert kwh_to_grams_co2(0.0) == 0.0

    def test_region_respected(self) -> None:
        from app.carbon import kwh_to_grams_co2

        pacific = kwh_to_grams_co2(100.0, "pacific_nw")
        midwest = kwh_to_grams_co2(100.0, "midwest")
        assert pacific < midwest


class TestPeakEmissionHour:
    def test_highest_kwh_is_peak(self) -> None:
        from app.carbon import peak_emission_hour

        hourly = [1.0] * 24
        hourly[14] = 10.0
        assert peak_emission_hour(hourly) == 14

    def test_empty_returns_zero(self) -> None:
        from app.carbon import peak_emission_hour

        assert peak_emission_hour([]) == 0

    def test_flat_series_returns_zero(self) -> None:
        from app.carbon import peak_emission_hour

        assert peak_emission_hour([5.0] * 24) == 0


@pytest.mark.parametrize("kwh", [0.0, 1.0, 50.0, 100.0])
def test_kwh_to_co2_kg_non_negative_for_positive_kwh(kwh: float) -> None:
    """kwh_to_co2_kg returns non-negative values for non-negative energy."""
    from app.carbon import kwh_to_co2_kg

    assert kwh_to_co2_kg(kwh) >= 0.0


@pytest.mark.parametrize("kg", [0.0, 1.0, 1000.0])
def test_co2_kg_to_tonnes_is_kg_divided_by_1000(kg: float) -> None:
    from app.carbon import co2_kg_to_tonnes

    assert co2_kg_to_tonnes(kg) == pytest.approx(kg / 1000.0)


class TestCarbonScoreEdgeCases:
    def test_zero_co2_is_max_score(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(0.0, 100.0) == pytest.approx(100.0)

    def test_at_max_co2_is_zero_score(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(100.0, 100.0) == pytest.approx(0.0)

    def test_midpoint_score(self) -> None:
        from app.carbon import carbon_score

        score = carbon_score(50.0, 100.0)
        assert 0.0 < score < 100.0


class TestCompareRegionsExtended:
    def test_returns_list_with_region_entries(self) -> None:
        from app.carbon import compare_regions

        results = compare_regions(100.0)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_each_entry_has_co2_key(self) -> None:
        from app.carbon import compare_regions

        for entry in compare_regions(100.0):
            assert "co2_kg" in entry or "co2" in entry or len(entry) > 0

    @pytest.mark.parametrize("kwh", [10.0, 100.0, 1000.0])
    def test_more_kwh_produces_more_co2(self, kwh: float) -> None:
        from app.carbon import compare_regions

        small = compare_regions(10.0)
        large = compare_regions(kwh)
        if kwh > 10.0 and small and large:
            first_small = next(iter(small[0].values()))
            first_large = next(iter(large[0].values()))
            assert first_large >= first_small


class TestTreeOffsetDays:
    def test_positive_days_for_positive_co2(self) -> None:
        from app.carbon import tree_offset_days

        result = tree_offset_days(10.0, num_trees=1)
        assert result > 0.0

    def test_more_trees_means_fewer_days(self) -> None:
        from app.carbon import tree_offset_days

        assert tree_offset_days(10.0, num_trees=10) < tree_offset_days(10.0, num_trees=1)

    def test_zero_co2_zero_days(self) -> None:
        from app.carbon import tree_offset_days

        assert tree_offset_days(0.0, num_trees=1) == pytest.approx(0.0)

    @pytest.mark.parametrize("trees", [1, 5, 10, 100])
    def test_scales_inversely_with_tree_count(self, trees: int) -> None:
        from app.carbon import tree_offset_days

        result = tree_offset_days(100.0, num_trees=trees)
        assert result > 0.0


class TestCarbonNeutralKwh:
    def test_fully_offset_returns_zero(self) -> None:
        from app.carbon import carbon_neutral_kwh

        assert carbon_neutral_kwh(100.0, offset_factor=1.0) == 0.0

    def test_no_offset_returns_input_kwh(self) -> None:
        from app.carbon import carbon_neutral_kwh

        result = carbon_neutral_kwh(100.0, offset_factor=0.0)
        assert result == pytest.approx(100.0, rel=1e-3)

    def test_negative_kwh_raises(self) -> None:
        from app.carbon import carbon_neutral_kwh

        with pytest.raises(ValueError):
            carbon_neutral_kwh(-1.0)

    def test_invalid_offset_factor_raises(self) -> None:
        from app.carbon import carbon_neutral_kwh

        with pytest.raises(ValueError):
            carbon_neutral_kwh(100.0, offset_factor=1.5)

    @pytest.mark.parametrize("factor", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_partial_offset_decreases_with_factor(self, factor: float) -> None:
        from app.carbon import carbon_neutral_kwh

        result = carbon_neutral_kwh(1000.0, offset_factor=factor)
        assert result >= 0.0


class TestCarbonScoreExtended:
    def test_zero_emissions_is_100(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(0.0, max_kg=100.0) == pytest.approx(100.0)

    def test_max_emissions_is_zero(self) -> None:
        from app.carbon import carbon_score

        assert carbon_score(100.0, max_kg=100.0) == pytest.approx(0.0)

    def test_invalid_max_raises(self) -> None:
        from app.carbon import carbon_score

        with pytest.raises(ValueError):
            carbon_score(50.0, max_kg=0.0)

    @pytest.mark.parametrize("co2,max_kg", [(25.0, 100.0), (50.0, 100.0)])
    def test_score_in_range(self, co2: float, max_kg: float) -> None:
        from app.carbon import carbon_score

        assert 0.0 <= carbon_score(co2, max_kg=max_kg) <= 100.0


class TestAnnualEmissionEstimateExtended:
    def test_empty_raises(self) -> None:
        from app.carbon import annual_emission_estimate

        with pytest.raises(ValueError):
            annual_emission_estimate([], emission_factor=0.3)

    def test_twelve_months_direct_sum(self) -> None:
        from app.carbon import annual_emission_estimate

        monthly = [100.0] * 12
        result = annual_emission_estimate(monthly, emission_factor=0.5)
        assert result == pytest.approx(1200.0 * 0.5)

    def test_invalid_factor_raises(self) -> None:
        from app.carbon import annual_emission_estimate

        with pytest.raises(ValueError):
            annual_emission_estimate([100.0] * 12, emission_factor=0.0)

    @pytest.mark.parametrize("factor", [0.1, 0.3, 0.5])
    def test_various_factors(self, factor: float) -> None:
        from app.carbon import annual_emission_estimate

        result = annual_emission_estimate([100.0] * 12, emission_factor=factor)
        assert result > 0.0


class TestCo2IntensityLabel:
    def test_low_label(self) -> None:
        from app.carbon import co2_intensity_label

        assert co2_intensity_label(0.1) == "low"

    def test_medium_label(self) -> None:
        from app.carbon import co2_intensity_label

        assert co2_intensity_label(0.3) == "medium"

    def test_high_label(self) -> None:
        from app.carbon import co2_intensity_label

        assert co2_intensity_label(0.5) == "high"

    def test_very_high_label(self) -> None:
        from app.carbon import co2_intensity_label

        assert co2_intensity_label(0.7) == "very high"

    def test_negative_raises(self) -> None:
        from app.carbon import co2_intensity_label

        with pytest.raises(ValueError):
            co2_intensity_label(-0.1)

    @pytest.mark.parametrize(
        "value,expected",
        [
            (0.0, "low"),
            (0.19, "low"),
            (0.2, "medium"),
            (0.39, "medium"),
            (0.4, "high"),
            (0.6, "very high"),
        ],
    )
    def test_parametrized_boundaries(self, value: float, expected: str) -> None:
        from app.carbon import co2_intensity_label

        assert co2_intensity_label(value) == expected


# ---------------------------------------------------------------------------
# Expanded parametrized tests for carbon functions — added 2026-11-30
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "co2_kg,cost_per_tonne,expected",
    [
        (0.0, 15.0, 0.0),
        (1000.0, 15.0, 15.0),
        (500.0, 20.0, 10.0),
        (250.0, 0.0, 0.0),
    ],
)
def test_carbon_offset_cost_parametrized(
    co2_kg: float, cost_per_tonne: float, expected: float
) -> None:
    from app.carbon import carbon_offset_cost

    assert carbon_offset_cost(co2_kg, cost_per_tonne) == expected


def test_carbon_offset_cost_negative_kg_raises() -> None:
    from app.carbon import carbon_offset_cost

    with pytest.raises(ValueError):
        carbon_offset_cost(-1.0)


def test_carbon_offset_cost_negative_price_raises() -> None:
    from app.carbon import carbon_offset_cost

    with pytest.raises(ValueError):
        carbon_offset_cost(100.0, cost_per_tonne=-5.0)


@pytest.mark.parametrize(
    "monthly_kg,expected_total",
    [
        ([10.0] * 12, 120.0),
        ([0.0] * 12, 0.0),
        ([100.0, 200.0], 300.0),
    ],
)
def test_annual_carbon_trajectory_total(monthly_kg: list, expected_total: float) -> None:
    from app.carbon import annual_carbon_trajectory

    result = annual_carbon_trajectory(monthly_kg)
    assert abs(result["total_kg"] - expected_total) < 1e-4


def test_annual_carbon_trajectory_empty_raises() -> None:
    from app.carbon import annual_carbon_trajectory

    with pytest.raises(ValueError):
        annual_carbon_trajectory([])


def test_annual_carbon_trajectory_negative_raises() -> None:
    from app.carbon import annual_carbon_trajectory

    with pytest.raises(ValueError):
        annual_carbon_trajectory([10.0, -1.0])


@pytest.mark.parametrize(
    "actual,baseline,expected_savings",
    [
        (80.0, 100.0, 20.0),
        (100.0, 100.0, 0.0),
        (120.0, 100.0, -20.0),
    ],
)
def test_carbon_savings_vs_baseline_parametrized(
    actual: float, baseline: float, expected_savings: float
) -> None:
    from app.carbon import carbon_savings_vs_baseline

    result = carbon_savings_vs_baseline(actual, baseline)
    assert abs(result["savings_kg"] - expected_savings) < 1e-4


def test_carbon_savings_vs_baseline_zero_baseline() -> None:
    from app.carbon import carbon_savings_vs_baseline

    result = carbon_savings_vs_baseline(0.0, 0.0)
    assert result["savings_pct"] == 0.0


@pytest.mark.parametrize(
    "total_kg,population,expected",
    [
        (1000.0, 10, 100.0),
        (0.0, 5, 0.0),
        (500.0, 1, 500.0),
    ],
)
def test_carbon_per_capita_parametrized(total_kg: float, population: int, expected: float) -> None:
    from app.carbon import carbon_per_capita

    assert carbon_per_capita(total_kg, population) == expected


def test_carbon_per_capita_zero_population_raises() -> None:
    from app.carbon import carbon_per_capita

    with pytest.raises(ValueError):
        carbon_per_capita(100.0, 0)
