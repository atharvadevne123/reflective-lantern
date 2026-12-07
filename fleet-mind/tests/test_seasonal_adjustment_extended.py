"""Extended tests for fleet-mind app/seasonal_adjustment.py."""

from __future__ import annotations

from datetime import date

import pytest

from app.seasonal_adjustment import (
    DEFAULT_SEASON_FACTORS,
    SEASON_MONTHS,
    adjust_forecast,
    adjustment_factor,
    season_for_date,
    seasonal_maintenance_schedule,
)


class TestSeasonForDateExtended:
    def test_december_is_winter(self) -> None:
        assert season_for_date(date(2024, 12, 15)) == "winter"

    def test_january_is_winter(self) -> None:
        assert season_for_date(date(2024, 1, 10)) == "winter"

    def test_february_is_winter(self) -> None:
        assert season_for_date(date(2024, 2, 20)) == "winter"

    def test_march_is_spring(self) -> None:
        assert season_for_date(date(2024, 3, 1)) == "spring"

    def test_june_is_summer(self) -> None:
        assert season_for_date(date(2024, 6, 21)) == "summer"

    def test_september_is_autumn(self) -> None:
        assert season_for_date(date(2024, 9, 1)) == "autumn"

    def test_november_is_autumn(self) -> None:
        assert season_for_date(date(2024, 11, 30)) == "autumn"

    @pytest.mark.parametrize(
        "month,expected",
        [
            (1, "winter"),
            (2, "winter"),
            (3, "spring"),
            (4, "spring"),
            (5, "spring"),
            (6, "summer"),
            (7, "summer"),
            (8, "summer"),
            (9, "autumn"),
            (10, "autumn"),
            (11, "autumn"),
            (12, "winter"),
        ],
    )
    def test_all_months(self, month: int, expected: str) -> None:
        d = date(2024, month, 15)
        assert season_for_date(d) == expected


class TestAdjustmentFactorExtended:
    def test_winter_has_highest_default_factor(self) -> None:
        d = date(2024, 1, 15)
        factor = adjustment_factor(d)
        assert factor == pytest.approx(1.25)

    def test_spring_has_factor_one(self) -> None:
        d = date(2024, 4, 15)
        assert adjustment_factor(d) == pytest.approx(1.0)

    def test_summer_factor(self) -> None:
        d = date(2024, 7, 15)
        assert adjustment_factor(d) == pytest.approx(1.1)

    def test_autumn_factor(self) -> None:
        d = date(2024, 10, 15)
        assert adjustment_factor(d) == pytest.approx(1.05)

    def test_custom_factors_used(self) -> None:
        custom = {"winter": 2.0, "spring": 1.5, "summer": 1.8, "autumn": 1.6}
        d = date(2024, 1, 15)
        assert adjustment_factor(d, factors=custom) == pytest.approx(2.0)

    def test_returns_float(self) -> None:
        assert isinstance(adjustment_factor(date(2024, 6, 1)), float)


class TestAdjustForecastExtended:
    def test_base_value_scaled_by_factor(self) -> None:
        d = date(2024, 1, 15)  # winter factor 1.25
        result = adjust_forecast(100.0, d)
        assert result == pytest.approx(125.0)

    def test_spring_no_change(self) -> None:
        d = date(2024, 4, 15)  # spring factor 1.0
        assert adjust_forecast(50.0, d) == pytest.approx(50.0)

    def test_zero_base_gives_zero(self) -> None:
        d = date(2024, 7, 15)
        assert adjust_forecast(0.0, d) == pytest.approx(0.0)

    def test_custom_factors_applied(self) -> None:
        custom = {"summer": 3.0, "spring": 1.0, "winter": 1.0, "autumn": 1.0}
        d = date(2024, 7, 15)
        assert adjust_forecast(10.0, d, factors=custom) == pytest.approx(30.0)


class TestSeasonalMaintenanceScheduleExtended:
    def test_returns_four_seasons(self) -> None:
        schedule = seasonal_maintenance_schedule(90, 2024)
        assert len(schedule) == 4

    def test_all_seasons_present(self) -> None:
        schedule = seasonal_maintenance_schedule(90, 2024)
        seasons = {entry["season"] for entry in schedule}
        assert seasons == set(SEASON_MONTHS.keys())

    def test_winter_interval_shorter(self) -> None:
        schedule = seasonal_maintenance_schedule(100, 2024)
        entry = next(e for e in schedule if e["season"] == "winter")
        spring_entry = next(e for e in schedule if e["season"] == "spring")
        assert entry["recommended_interval_days"] <= spring_entry["recommended_interval_days"]

    def test_minimum_interval_one(self) -> None:
        schedule = seasonal_maintenance_schedule(1, 2024)
        for entry in schedule:
            assert entry["recommended_interval_days"] >= 1

    def test_adjustment_factor_in_entry(self) -> None:
        schedule = seasonal_maintenance_schedule(90, 2024)
        for entry in schedule:
            assert "adjustment_factor" in entry

    def test_custom_factors_respected(self) -> None:
        custom = {"winter": 2.0, "spring": 1.0, "summer": 1.0, "autumn": 1.0}
        schedule = seasonal_maintenance_schedule(100, 2024, factors=custom)
        winter = next(e for e in schedule if e["season"] == "winter")
        assert winter["recommended_interval_days"] == 50


class TestDefaultConstantsExtended:
    def test_default_factors_has_all_seasons(self) -> None:
        for season in SEASON_MONTHS:
            assert season in DEFAULT_SEASON_FACTORS

    def test_all_factors_positive(self) -> None:
        for factor in DEFAULT_SEASON_FACTORS.values():
            assert factor > 0.0

    def test_season_months_cover_all_twelve(self) -> None:
        all_months = set()
        for months in SEASON_MONTHS.values():
            all_months.update(months)
        assert all_months == set(range(1, 13))
