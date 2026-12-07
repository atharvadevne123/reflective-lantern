"""Extended tests for fleet-mind app/risk_scorer.py."""

from __future__ import annotations

import pytest

from app.risk_scorer import (
    WEIGHT_AGE,
    WEIGHT_ANOMALY,
    WEIGHT_MILEAGE,
    WEIGHT_OVERDUE,
    RiskInput,
    component_scores,
    composite_risk_score,
    fleet_risk_summary,
    risk_tier,
)


def _low_risk() -> RiskInput:
    return RiskInput(
        vehicle_id="VH-LOW",
        anomaly_score=0.0,
        days_maintenance_overdue=0,
        vehicle_age_years=0.0,
        odometer_km=0.0,
    )


def _high_risk() -> RiskInput:
    return RiskInput(
        vehicle_id="VH-HIGH",
        anomaly_score=1.0,
        days_maintenance_overdue=90,
        vehicle_age_years=15.0,
        odometer_km=500_000.0,
    )


class TestComponentScoresExtended:
    def test_all_zero_gives_zero_components(self) -> None:
        c = component_scores(_low_risk())
        assert all(v == pytest.approx(0.0) for v in c.values())

    def test_all_max_gives_one_components(self) -> None:
        c = component_scores(_high_risk())
        assert all(v == pytest.approx(1.0) for v in c.values())

    def test_all_expected_keys_present(self) -> None:
        c = component_scores(_low_risk())
        assert set(c.keys()) == {"anomaly", "overdue_maintenance", "age", "mileage"}

    def test_anomaly_clamped_above_one(self) -> None:
        inp = RiskInput(
            "v",
            anomaly_score=5.0,
            days_maintenance_overdue=0,
            vehicle_age_years=0.0,
            odometer_km=0.0,
        )
        c = component_scores(inp)
        assert c["anomaly"] == pytest.approx(1.0)

    def test_anomaly_clamped_below_zero(self) -> None:
        inp = RiskInput(
            "v",
            anomaly_score=-1.0,
            days_maintenance_overdue=0,
            vehicle_age_years=0.0,
            odometer_km=0.0,
        )
        c = component_scores(inp)
        assert c["anomaly"] == pytest.approx(0.0)

    def test_overdue_90_days_gives_one(self) -> None:
        inp = RiskInput(
            "v",
            anomaly_score=0.0,
            days_maintenance_overdue=90,
            vehicle_age_years=0.0,
            odometer_km=0.0,
        )
        c = component_scores(inp)
        assert c["overdue_maintenance"] == pytest.approx(1.0)

    def test_overdue_45_days_gives_half(self) -> None:
        inp = RiskInput(
            "v",
            anomaly_score=0.0,
            days_maintenance_overdue=45,
            vehicle_age_years=0.0,
            odometer_km=0.0,
        )
        c = component_scores(inp)
        assert c["overdue_maintenance"] == pytest.approx(0.5, abs=0.01)

    def test_all_values_in_zero_one_range(self) -> None:
        for inp in [_low_risk(), _high_risk()]:
            for v in component_scores(inp).values():
                assert 0.0 <= v <= 1.0


class TestCompositeRiskScoreExtended:
    def test_zero_risk_input_gives_zero(self) -> None:
        assert composite_risk_score(_low_risk()) == pytest.approx(0.0)

    def test_max_risk_gives_one(self) -> None:
        assert composite_risk_score(_high_risk()) == pytest.approx(1.0)

    def test_weights_sum_to_one(self) -> None:
        assert WEIGHT_ANOMALY + WEIGHT_OVERDUE + WEIGHT_AGE + WEIGHT_MILEAGE == pytest.approx(1.0)

    def test_always_between_zero_and_one(self) -> None:
        inps = [_low_risk(), _high_risk()]
        for inp in inps:
            score = composite_risk_score(inp)
            assert 0.0 <= score <= 1.0

    def test_higher_anomaly_increases_score(self) -> None:
        low = RiskInput(
            "v",
            anomaly_score=0.0,
            days_maintenance_overdue=0,
            vehicle_age_years=5.0,
            odometer_km=100_000.0,
        )
        high = RiskInput(
            "v",
            anomaly_score=1.0,
            days_maintenance_overdue=0,
            vehicle_age_years=5.0,
            odometer_km=100_000.0,
        )
        assert composite_risk_score(high) > composite_risk_score(low)


class TestRiskTierExtended:
    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (0.0, "LOW"),
            (0.249, "LOW"),
            (0.25, "MEDIUM"),
            (0.499, "MEDIUM"),
            (0.50, "HIGH"),
            (0.749, "HIGH"),
            (0.75, "CRITICAL"),
            (1.0, "CRITICAL"),
        ],
    )
    def test_boundaries(self, score: float, expected: str) -> None:
        assert risk_tier(score) == expected

    def test_tier_always_valid(self) -> None:
        valid = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        for score in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
            assert risk_tier(score) in valid


class TestFleetRiskSummaryExtended:
    def test_empty_fleet_all_zeros(self) -> None:
        summary = fleet_risk_summary([])
        assert summary["count"] == 0
        assert summary["mean_score"] == pytest.approx(0.0)
        assert summary["critical_count"] == 0
        assert summary["high_count"] == 0

    def test_single_low_risk_vehicle(self) -> None:
        summary = fleet_risk_summary([_low_risk()])
        assert summary["count"] == 1
        assert summary["critical_count"] == 0

    def test_single_high_risk_vehicle(self) -> None:
        summary = fleet_risk_summary([_high_risk()])
        assert summary["critical_count"] == 1

    def test_mixed_fleet_counts(self) -> None:
        summary = fleet_risk_summary([_low_risk(), _high_risk()])
        assert summary["count"] == 2
        assert summary["mean_score"] > 0.0

    def test_mean_score_in_range(self) -> None:
        summary = fleet_risk_summary([_low_risk(), _high_risk()])
        assert 0.0 <= summary["mean_score"] <= 1.0
