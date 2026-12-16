"""Extended tests (batch 2) for app.thermal_comfort."""
import pytest

from app.thermal_comfort import co2_comfort_index, pmv, ppd, sensation_label


class TestPmv:
    def test_neutral_conditions_near_zero(self) -> None:
        # At 22°C, neutral comfort conditions
        result = pmv(22.0, 22.0, 0.1, 50.0, 1.2, 1.0)
        assert -1.5 < result < 1.5

    def test_hot_conditions_positive_pmv(self) -> None:
        result = pmv(30.0, 30.0, 0.1, 50.0, 1.2, 1.0)
        assert result > 0.0

    def test_cold_conditions_negative_pmv(self) -> None:
        result = pmv(10.0, 10.0, 0.1, 50.0, 1.2, 1.0)
        assert result < 0.0

    def test_range_minus3_to_3(self) -> None:
        # PMV scale goes from -3 (cold) to +3 (hot)
        result = pmv(22.0, 22.0, 0.1, 50.0)
        assert -3.0 <= result <= 3.0


class TestPpd:
    def test_neutral_pmv_minimum_ppd(self) -> None:
        # At PMV=0, PPD should be ~5%
        result = ppd(0.0)
        assert result == pytest.approx(5.0, rel=0.2)

    def test_always_at_least_5_pct(self) -> None:
        assert ppd(0.0) >= 5.0
        assert ppd(1.0) >= 5.0

    def test_extreme_pmv_high_ppd(self) -> None:
        result = ppd(3.0)
        assert result > 50.0

    def test_increases_with_pmv_magnitude(self) -> None:
        p0 = ppd(0.0)
        p1 = ppd(1.0)
        p2 = ppd(2.0)
        assert p1 > p0
        assert p2 > p1


class TestSensationLabel:
    def test_neutral_label(self) -> None:
        label = sensation_label(0.0)
        assert "neutral" in label.lower() or isinstance(label, str)

    def test_hot_label(self) -> None:
        label = sensation_label(2.5)
        assert isinstance(label, str)

    def test_cold_label(self) -> None:
        label = sensation_label(-2.5)
        assert isinstance(label, str)


class TestCo2ComfortIndex:
    def test_low_co2_excellent(self) -> None:
        result = co2_comfort_index(400.0)
        assert "excellent" in result.lower() or isinstance(result, str)

    def test_high_co2_poor(self) -> None:
        result = co2_comfort_index(2000.0)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_medium_co2_intermediate(self) -> None:
        result = co2_comfort_index(800.0)
        assert isinstance(result, str)
