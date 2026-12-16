"""Extended tests (batch 2) for app.grid_balancing."""
import pytest

from app.grid_balancing import (
    droop_response_kw,
    frequency_deviation,
    frequency_nadir,
    frequency_reserve_requirement,
    rocof,
)


class TestFrequencyDeviation:
    def test_nominal_zero_deviation(self) -> None:
        assert frequency_deviation(50.0, 50.0) == pytest.approx(0.0)

    def test_under_frequency_negative(self) -> None:
        result = frequency_deviation(49.5, 50.0)
        assert result == pytest.approx(-0.5)

    def test_over_frequency_positive(self) -> None:
        result = frequency_deviation(50.3, 50.0)
        assert result == pytest.approx(0.3)

    def test_us_nominal(self) -> None:
        assert frequency_deviation(60.0, 60.0) == pytest.approx(0.0)


class TestDroopResponseKw:
    def test_zero_deviation_zero_response(self) -> None:
        assert droop_response_kw(0.0, 100.0) == pytest.approx(0.0)

    def test_negative_deviation_positive_response(self) -> None:
        result = droop_response_kw(-0.5, 100.0)
        assert result > 0.0

    def test_proportional_to_deviation(self) -> None:
        r1 = droop_response_kw(-0.5, 100.0)
        r2 = droop_response_kw(-1.0, 100.0)
        assert r2 == pytest.approx(2 * r1, rel=1e-3)

    def test_proportional_to_capacity(self) -> None:
        r1 = droop_response_kw(-0.5, 100.0)
        r2 = droop_response_kw(-0.5, 200.0)
        assert r2 == pytest.approx(2 * r1)


class TestRocof:
    def test_flat_frequency_zero_rocof(self) -> None:
        samples = [50.0] * 10
        result = rocof(samples, 0.1)
        assert abs(result) < 1e-6

    def test_declining_frequency_negative_rocof(self) -> None:
        samples = [50.0 - i * 0.1 for i in range(10)]
        result = rocof(samples, 1.0)
        assert result < 0.0

    def test_magnitude_proportional_to_rate(self) -> None:
        s1 = [50.0 - i * 0.1 for i in range(10)]
        s2 = [50.0 - i * 0.2 for i in range(10)]
        r1 = abs(rocof(s1, 1.0))
        r2 = abs(rocof(s2, 1.0))
        assert r2 == pytest.approx(2 * r1, rel=1e-3)


class TestFrequencyNadir:
    def test_zero_rocof_no_change(self) -> None:
        # With zero RoCoF the nadir should equal initial
        result = frequency_nadir(50.0, 0.0, 1.0)
        assert result == pytest.approx(50.0)

    def test_negative_rocof_lowers_nadir(self) -> None:
        result = frequency_nadir(50.0, -1.0, 1.0)
        assert result < 50.0

    def test_nadir_proportional_to_delay(self) -> None:
        n1 = frequency_nadir(50.0, -0.5, 1.0)
        n2 = frequency_nadir(50.0, -0.5, 2.0)
        assert n2 < n1


class TestFrequencyReserveRequirement:
    def test_reserve_covers_largest_infeed(self) -> None:
        result = frequency_reserve_requirement(1000.0, 200.0)
        assert result >= 200.0

    def test_reserve_at_least_margin_pct(self) -> None:
        result = frequency_reserve_requirement(1000.0, 50.0, 20.0)
        assert result >= 200.0  # 20% of 1000 = 200

    def test_larger_infeed_higher_reserve(self) -> None:
        r1 = frequency_reserve_requirement(1000.0, 100.0)
        r2 = frequency_reserve_requirement(1000.0, 300.0)
        assert r2 >= r1
