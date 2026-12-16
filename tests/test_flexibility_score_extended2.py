"""Extended tests (batch 2) for app.flexibility_score."""
import pytest

from app.flexibility_score import (
    flexibility_potential,
    load_variability_score,
    overall_flexibility_score,
    peak_contribution_score,
    response_readiness_score,
)


class TestFlexibilityPotential:
    def test_no_shiftable_zero(self) -> None:
        assert flexibility_potential(0.0, 100.0) == pytest.approx(0.0)

    def test_all_shiftable_one(self) -> None:
        assert flexibility_potential(100.0, 100.0) == pytest.approx(1.0)

    def test_half_shiftable(self) -> None:
        assert flexibility_potential(50.0, 100.0) == pytest.approx(0.5)

    def test_proportional(self) -> None:
        p1 = flexibility_potential(25.0, 100.0)
        p2 = flexibility_potential(50.0, 100.0)
        assert p2 == pytest.approx(2 * p1)


class TestLoadVariabilityScore:
    def test_flat_load_low_score(self) -> None:
        flat = [100.0] * 24
        result = load_variability_score(flat)
        assert result == pytest.approx(0.0)

    def test_variable_load_positive_score(self) -> None:
        variable = [10.0 if i % 2 == 0 else 100.0 for i in range(24)]
        result = load_variability_score(variable)
        assert result > 0.0

    def test_more_variable_higher_score(self) -> None:
        low_var = [100.0, 110.0, 100.0, 110.0] * 6
        high_var = [10.0, 200.0, 10.0, 200.0] * 6
        s1 = load_variability_score(low_var)
        s2 = load_variability_score(high_var)
        assert s2 > s1


class TestResponseReadinessScore:
    def test_instant_response_full_score(self) -> None:
        assert response_readiness_score(0) == pytest.approx(100.0)

    def test_sixty_minutes_zero_score(self) -> None:
        result = response_readiness_score(60)
        assert result == pytest.approx(0.0)

    def test_thirty_minutes_half_score(self) -> None:
        result = response_readiness_score(30)
        assert result == pytest.approx(50.0, rel=0.1)

    def test_decreases_with_time(self) -> None:
        s1 = response_readiness_score(10)
        s2 = response_readiness_score(30)
        assert s1 > s2


class TestOverallFlexibilityScore:
    def test_all_max_returns_max(self) -> None:
        result = overall_flexibility_score(100.0, 100.0, 100.0)
        assert result == pytest.approx(100.0)

    def test_all_zero_returns_zero(self) -> None:
        result = overall_flexibility_score(0.0, 0.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_weights_applied(self) -> None:
        # (60*1 + 20*0 + 20*0) = 60
        result = overall_flexibility_score(100.0, 0.0, 0.0, weights=(0.6, 0.2, 0.2))
        assert result == pytest.approx(60.0)
