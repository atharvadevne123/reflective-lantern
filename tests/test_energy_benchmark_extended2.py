"""Extended tests (batch 2) for app.energy_benchmark."""
import pytest

from app.energy_benchmark import (
    energy_use_intensity,
    grade_from_score,
    percentile_rank,
    savings_potential,
    score_from_percentile,
)


class TestEnergyUseIntensity:
    def test_basic_calculation(self) -> None:
        assert energy_use_intensity(5000.0, 50.0) == pytest.approx(100.0)

    def test_zero_area_raises(self) -> None:
        with pytest.raises((ValueError, ZeroDivisionError)):
            energy_use_intensity(5000.0, 0.0)

    def test_proportional_to_consumption(self) -> None:
        e1 = energy_use_intensity(1000.0, 100.0)
        e2 = energy_use_intensity(2000.0, 100.0)
        assert e2 == pytest.approx(2 * e1)


class TestPercentileRank:
    def test_best_in_cohort_high_rank(self) -> None:
        # EUI = 50 beats all with EUI 100, 150, 200 → 100th percentile
        result = percentile_rank(50.0, [100.0, 150.0, 200.0])
        assert result == pytest.approx(100.0)

    def test_worst_in_cohort_low_rank(self) -> None:
        result = percentile_rank(300.0, [100.0, 150.0, 200.0])
        assert result == pytest.approx(0.0)

    def test_in_middle(self) -> None:
        result = percentile_rank(150.0, [100.0, 150.0, 200.0])
        assert 0.0 < result < 100.0


class TestScoreFromPercentile:
    def test_top_percentile_top_score(self) -> None:
        assert score_from_percentile(100.0) == 100

    def test_zero_percentile_low_score(self) -> None:
        assert score_from_percentile(0.0) == 1

    def test_fifty_percentile_midrange(self) -> None:
        result = score_from_percentile(50.0)
        assert 1 <= result <= 100


class TestSavingsPotential:
    def test_at_target_zero_savings(self) -> None:
        assert savings_potential(10000.0, 100.0, 100.0) == pytest.approx(0.0)

    def test_above_target_positive_savings(self) -> None:
        result = savings_potential(10000.0, 100.0, 80.0)
        assert result > 0.0

    def test_proportional_to_gap(self) -> None:
        s1 = savings_potential(10000.0, 100.0, 80.0)
        s2 = savings_potential(10000.0, 100.0, 60.0)
        assert s2 > s1


class TestGradeFromScore:
    def test_top_score_a(self) -> None:
        assert grade_from_score(100) == "A"

    def test_low_score_f_or_low_grade(self) -> None:
        grade = grade_from_score(10)
        assert grade in {"D", "E", "F"}

    def test_grade_string(self) -> None:
        grade = grade_from_score(50)
        assert isinstance(grade, str)
        assert len(grade) >= 1
