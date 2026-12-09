"""Extended tests for fuel_poverty_rate in app.energy_poverty."""

from __future__ import annotations

import pytest

from app.energy_poverty import (
    FuelPovertyAssessment,
    PovertyMethod,
    fuel_poverty_rate,
)


def _make_assessment(is_poor: bool) -> FuelPovertyAssessment:
    return FuelPovertyAssessment(
        household_id="h1",
        annual_energy_cost=2000.0,
        annual_income=10000.0,
        energy_cost_ratio=0.2,
        is_fuel_poor=is_poor,
        method=PovertyMethod.TEN_PERCENT,
        vulnerability_score=30.0,
        recommended_interventions=[],
    )


class TestFuelPovertyRate:
    def test_empty_list_returns_zero(self) -> None:
        assert fuel_poverty_rate([]) == 0.0

    def test_all_poor_returns_one(self) -> None:
        assessments = [_make_assessment(True) for _ in range(5)]
        assert fuel_poverty_rate(assessments) == pytest.approx(1.0)

    def test_none_poor_returns_zero(self) -> None:
        assessments = [_make_assessment(False) for _ in range(5)]
        assert fuel_poverty_rate(assessments) == pytest.approx(0.0)

    def test_half_poor_returns_half(self) -> None:
        assessments = [_make_assessment(True)] * 3 + [_make_assessment(False)] * 3
        assert fuel_poverty_rate(assessments) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "poor_count,total,expected_rate",
        [
            (1, 10, 0.1),
            (3, 4, 0.75),
            (0, 7, 0.0),
            (7, 7, 1.0),
        ],
    )
    def test_parametrized(
        self, poor_count: int, total: int, expected_rate: float
    ) -> None:
        assessments = [_make_assessment(True)] * poor_count + [
            _make_assessment(False)
        ] * (total - poor_count)
        assert fuel_poverty_rate(assessments) == pytest.approx(expected_rate, rel=1e-4)
