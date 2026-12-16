"""Extended tests (batch 2) for app.weather_normalization."""
import pytest

from app.weather_normalization import (
    cooling_degree_days,
    heating_degree_days,
    normalization_factor,
    normalize_consumption,
)


class TestHeatingDegreeDays:
    def test_all_above_base_zero_hdd(self) -> None:
        # All days at 25°C, base 18°C → no heating needed
        assert heating_degree_days([25.0, 25.0, 25.0]) == pytest.approx(0.0)

    def test_all_below_base_accumulate_hdd(self) -> None:
        # 7 days at 10°C, base 18°C → 7 * 8 = 56 HDD
        assert heating_degree_days([10.0] * 7) == pytest.approx(56.0)

    def test_proportional_to_days(self) -> None:
        hdd1 = heating_degree_days([5.0] * 10)
        hdd2 = heating_degree_days([5.0] * 20)
        assert hdd2 == pytest.approx(2 * hdd1)

    def test_custom_base_temperature(self) -> None:
        # At 15°C with base 20°C → 5 HDD/day
        result = heating_degree_days([15.0] * 5, base_temperature_c=20.0)
        assert result == pytest.approx(25.0)


class TestCoolingDegreeDays:
    def test_all_below_base_zero_cdd(self) -> None:
        assert cooling_degree_days([10.0, 12.0, 15.0]) == pytest.approx(0.0)

    def test_all_above_base_accumulate_cdd(self) -> None:
        # 7 days at 25°C, base 18°C → 7 * 7 = 49 CDD
        assert cooling_degree_days([25.0] * 7) == pytest.approx(49.0)

    def test_proportional_to_days(self) -> None:
        cdd1 = cooling_degree_days([30.0] * 5)
        cdd2 = cooling_degree_days([30.0] * 10)
        assert cdd2 == pytest.approx(2 * cdd1)


class TestNormalizationFactor:
    def test_equal_degree_days_factor_one(self) -> None:
        assert normalization_factor(500.0, 500.0) == pytest.approx(1.0)

    def test_warmer_year_factor_above_one(self) -> None:
        # Milder year (fewer HDD) → scale up to baseline
        result = normalization_factor(500.0, 300.0)
        assert result > 1.0

    def test_colder_year_factor_below_one(self) -> None:
        result = normalization_factor(500.0, 700.0)
        assert result < 1.0


class TestNormalizeConsumption:
    def test_same_degree_days_unchanged(self) -> None:
        result = normalize_consumption(10000.0, 500.0, 500.0)
        assert result == pytest.approx(10000.0)

    def test_fewer_current_dds_increases_consumption(self) -> None:
        result = normalize_consumption(10000.0, 500.0, 250.0)
        assert result > 10000.0

    def test_proportional_to_ratio(self) -> None:
        result = normalize_consumption(1000.0, 400.0, 200.0)
        assert result == pytest.approx(2000.0)
