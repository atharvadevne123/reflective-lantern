"""Extended tests for app.demand_response module."""

from __future__ import annotations

import pytest

from app.demand_response import (
    DREvent,
    DREventType,
    DRParticipant,
    DRProgram,
    compute_curtailment_target,
    dr_event_duration_hours,
    schedule_dr_event,
)


class TestDREvent:
    def test_event_has_correct_id(self) -> None:
        event = schedule_dr_event("E1", DREventType.EMERGENCY, 10, 2, 100.0)
        assert event.event_id == "E1"

    def test_event_has_correct_start_hour(self) -> None:
        event = schedule_dr_event("E2", DREventType.ECONOMIC, 14, 3, 50.0)
        assert event.start_hour == 14

    def test_event_has_correct_duration(self) -> None:
        event = schedule_dr_event("E3", DREventType.EMERGENCY, 8, 4, 200.0)
        assert event.duration_hours == 4

    def test_start_hour_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            schedule_dr_event("E4", DREventType.EMERGENCY, 24, 1, 100.0)

    def test_negative_start_hour_raises(self) -> None:
        with pytest.raises(ValueError):
            schedule_dr_event("E5", DREventType.EMERGENCY, -1, 1, 100.0)

    def test_zero_duration_raises(self) -> None:
        with pytest.raises(ValueError):
            schedule_dr_event("E6", DREventType.EMERGENCY, 10, 0, 100.0)

    @pytest.mark.parametrize(
        "start_hour",
        [0, 6, 12, 18, 23],
    )
    def test_valid_start_hours(self, start_hour: int) -> None:
        event = schedule_dr_event("E7", DREventType.ECONOMIC, start_hour, 1, 50.0)
        assert event.start_hour == start_hour


class TestDREventDuration:
    def test_positive_duration(self) -> None:
        event = DREvent(
            event_id="X1",
            event_type=DREventType.EMERGENCY,
            start_hour=10,
            duration_hours=3,
            target_reduction_kw=100.0,
        )
        assert dr_event_duration_hours(event) == pytest.approx(3.0)

    def test_zero_duration_returns_zero(self) -> None:
        event = DREvent(
            event_id="X2",
            event_type=DREventType.EMERGENCY,
            start_hour=10,
            duration_hours=0,
            target_reduction_kw=100.0,
        )
        assert dr_event_duration_hours(event) == pytest.approx(0.0)


class TestComputeCurtailmentTarget:
    def test_zero_reduction_returns_zero(self) -> None:
        assert compute_curtailment_target(1000.0, 0.0, 4.0) == pytest.approx(0.0)

    def test_full_reduction(self) -> None:
        result = compute_curtailment_target(1000.0, 100.0, 4.0)
        assert result == pytest.approx(1000.0)

    def test_reduction_gt_100_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_curtailment_target(1000.0, 101.0, 4.0)

    def test_negative_duration_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_curtailment_target(1000.0, 50.0, -1.0)

    @pytest.mark.parametrize(
        "baseline,pct,hours,expected",
        [
            (2000.0, 50.0, 4.0, 1000.0),
            (1000.0, 25.0, 2.0, 250.0),
            (500.0, 10.0, 1.0, 50.0),
        ],
    )
    def test_known_values(
        self,
        baseline: float,
        pct: float,
        hours: float,
        expected: float,
    ) -> None:
        result = compute_curtailment_target(baseline, pct, hours)
        assert result == pytest.approx(expected, rel=1e-5)


class TestDRParticipant:
    def test_participant_has_customer_id(self) -> None:
        p = DRParticipant(customer_id="P1", baseline_kw=100.0)
        assert p.customer_id == "P1"

    def test_participant_has_baseline(self) -> None:
        p = DRParticipant(customer_id="P2", baseline_kw=250.0)
        assert p.baseline_kw == pytest.approx(250.0)

    def test_capable_reduction_kw(self) -> None:
        p = DRParticipant(customer_id="P3", baseline_kw=100.0, reduction_capability_pct=20.0)
        assert p.capable_reduction_kw == pytest.approx(20.0)

    def test_opt_out_increments(self) -> None:
        p = DRParticipant(customer_id="P4", baseline_kw=100.0)
        p.opt_out()
        assert p.opt_outs == 1


class TestDRProgram:
    def test_program_starts_empty(self) -> None:
        prog = DRProgram(name="Test Program")
        assert len(prog.participants) == 0

    def test_program_name_set(self) -> None:
        prog = DRProgram(name="Another")
        assert prog.name == "Another"
