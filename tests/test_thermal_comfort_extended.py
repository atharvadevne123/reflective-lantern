"""Extended tests for app.thermal_comfort – pmv, ppd, comfort_category, sensation_label, co2_comfort_index."""

from __future__ import annotations

import pytest

from app.thermal_comfort import (
    ComfortCategory,
    co2_comfort_index,
    comfort_category,
    ppd,
    sensation_label,
)


class TestCo2ComfortIndex:
    def test_low_co2_excellent(self) -> None:
        assert co2_comfort_index(400) == "excellent"

    def test_boundary_600_is_excellent(self) -> None:
        assert co2_comfort_index(600) == "excellent"

    def test_601_is_good(self) -> None:
        assert co2_comfort_index(601) == "good"

    def test_boundary_1000_is_good(self) -> None:
        assert co2_comfort_index(1000) == "good"

    def test_1001_is_acceptable(self) -> None:
        assert co2_comfort_index(1001) == "acceptable"

    def test_boundary_1500_is_acceptable(self) -> None:
        assert co2_comfort_index(1500) == "acceptable"

    def test_above_1500_is_poor(self) -> None:
        assert co2_comfort_index(1501) == "poor"

    def test_very_high_co2_poor(self) -> None:
        assert co2_comfort_index(5000) == "poor"

    def test_negative_co2_raises(self) -> None:
        with pytest.raises(ValueError):
            co2_comfort_index(-1)

    @pytest.mark.parametrize(
        "ppm,expected",
        [
            (350, "excellent"),
            (800, "good"),
            (1200, "acceptable"),
            (2000, "poor"),
        ],
    )
    def test_parametrized(self, ppm: float, expected: str) -> None:
        assert co2_comfort_index(ppm) == expected


class TestPpd:
    def test_pmv_zero_minimum_dissatisfied(self) -> None:
        # At PMV=0 PPD is ~5% (the mathematical minimum)
        result = ppd(0.0)
        assert result == pytest.approx(5.0, abs=0.1)

    def test_pmv_one_above_minimum(self) -> None:
        result = ppd(1.0)
        assert result > 5.0

    def test_ppd_bounded_above_100(self) -> None:
        result = ppd(3.0)
        assert result <= 100.0

    def test_ppd_bounded_below_5(self) -> None:
        result = ppd(0.0)
        assert result >= 5.0

    def test_symmetry_positive_negative(self) -> None:
        assert ppd(1.0) == pytest.approx(ppd(-1.0))


class TestComfortCategory:
    def test_ppd_5_is_category_i(self) -> None:
        assert comfort_category(5.0) == ComfortCategory.CATEGORY_I

    def test_ppd_7_is_category_ii(self) -> None:
        assert comfort_category(7.0) == ComfortCategory.CATEGORY_II

    def test_ppd_12_is_category_iii(self) -> None:
        assert comfort_category(12.0) == ComfortCategory.CATEGORY_III

    def test_ppd_above_15_is_outside(self) -> None:
        result = comfort_category(20.0)
        assert result not in (ComfortCategory.CATEGORY_I, ComfortCategory.CATEGORY_II, ComfortCategory.CATEGORY_III)


class TestSensationLabel:
    @pytest.mark.parametrize(
        "pmv,expected",
        [
            (-3.0, "Cold"),
            (-2.0, "Cool"),
            (-1.0, "Slightly Cool"),
            (0.0, "Neutral"),
            (1.0, "Slightly Warm"),
            (2.0, "Warm"),
            (3.0, "Hot"),
        ],
    )
    def test_labels(self, pmv: float, expected: str) -> None:
        assert sensation_label(pmv) == expected
