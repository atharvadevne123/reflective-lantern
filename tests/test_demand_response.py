"""Tests for the demand_response module."""

from __future__ import annotations

import pytest

from app.demand_response import (
    DREvent,
    DREventType,
    DRParticipant,
    DRProgram,
    compute_curtailment_target,
    schedule_dr_event,
)

# ---------------------------------------------------------------------------
# DREvent
# ---------------------------------------------------------------------------


def test_dr_event_end_hour() -> None:
    evt = DREvent(
        "e1", DREventType.ECONOMIC, start_hour=14, duration_hours=2, target_reduction_kw=50.0
    )
    assert evt.end_hour == 16


def test_dr_event_overlaps_true() -> None:
    a = DREvent("a", DREventType.ECONOMIC, 10, 4, 10.0)
    b = DREvent("b", DREventType.CAPACITY, 12, 2, 10.0)
    assert a.overlaps(b) is True


def test_dr_event_overlaps_false_adjacent() -> None:
    a = DREvent("a", DREventType.ECONOMIC, 10, 2, 10.0)
    b = DREvent("b", DREventType.CAPACITY, 12, 2, 10.0)
    assert a.overlaps(b) is False


def test_dr_event_overlaps_false_before() -> None:
    a = DREvent("a", DREventType.ECONOMIC, 6, 2, 10.0)
    b = DREvent("b", DREventType.CAPACITY, 10, 2, 10.0)
    assert a.overlaps(b) is False


def test_dr_event_to_dict_keys() -> None:
    evt = DREvent("e1", DREventType.EMERGENCY, 8, 3, 100.0, region="NE")
    d = evt.to_dict()
    assert set(d.keys()) == {
        "event_id",
        "event_type",
        "start_hour",
        "end_hour",
        "duration_hours",
        "target_reduction_kw",
        "region",
    }


def test_dr_event_to_dict_values() -> None:
    evt = DREvent("e1", DREventType.EMERGENCY, 8, 3, 100.0, region="NE")
    d = evt.to_dict()
    assert d["event_type"] == "emergency"
    assert d["region"] == "NE"


# ---------------------------------------------------------------------------
# DRParticipant
# ---------------------------------------------------------------------------


def test_dr_participant_capable_reduction() -> None:
    p = DRParticipant("cust-1", baseline_kw=100.0, reduction_capability_pct=15.0)
    assert p.capable_reduction_kw == pytest.approx(15.0)


def test_dr_participant_opt_out_increments() -> None:
    p = DRParticipant("cust-1")
    p.opt_out()
    p.opt_out()
    assert p.opt_outs == 2


def test_dr_participant_to_dict_keys() -> None:
    p = DRParticipant("cust-1", baseline_kw=50.0)
    d = p.to_dict()
    assert "customer_id" in d
    assert "capable_reduction_kw" in d


def test_dr_participant_zero_reduction() -> None:
    p = DRParticipant("c", baseline_kw=0.0, reduction_capability_pct=20.0)
    assert p.capable_reduction_kw == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# DRProgram
# ---------------------------------------------------------------------------


@pytest.fixture()
def program() -> DRProgram:
    return DRProgram(name="GridFlex")


def test_program_enrolled_count(program) -> None:
    program.add_participant(DRParticipant("c1", enrolled=True))
    program.add_participant(DRParticipant("c2", enrolled=False))
    assert program.enrolled_count == 1


def test_program_total_capable_reduction(program) -> None:
    program.add_participant(DRParticipant("c1", baseline_kw=100.0, reduction_capability_pct=10.0))
    program.add_participant(DRParticipant("c2", baseline_kw=200.0, reduction_capability_pct=5.0))
    assert program.total_capable_reduction_kw == pytest.approx(20.0)


def test_program_coverage_ratio_sufficient(program) -> None:
    program.add_participant(DRParticipant("c1", baseline_kw=1000.0, reduction_capability_pct=10.0))
    evt = DREvent("e", DREventType.CAPACITY, 10, 2, 50.0)
    assert program.coverage_ratio(evt) >= 1.0


def test_program_coverage_ratio_insufficient(program) -> None:
    program.add_participant(DRParticipant("c1", baseline_kw=100.0, reduction_capability_pct=5.0))
    evt = DREvent("e", DREventType.CAPACITY, 10, 2, 500.0)
    assert program.coverage_ratio(evt) < 1.0


def test_program_coverage_ratio_zero_target(program) -> None:
    evt = DREvent("e", DREventType.ECONOMIC, 10, 1, 0.0)
    assert program.coverage_ratio(evt) == pytest.approx(1.0)


def test_program_to_dict_keys(program) -> None:
    d = program.to_dict()
    assert set(d.keys()) == {"name", "enrolled_count", "total_capable_reduction_kw", "event_count"}


# ---------------------------------------------------------------------------
# compute_curtailment_target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baseline,reduction_pct,duration,expected",
    [
        (100.0, 10.0, 1.0, 10.0),
        (200.0, 50.0, 2.0, 100.0 * 2.0 / 2.0),
        (100.0, 0.0, 2.0, 0.0),
        (100.0, 100.0, 1.0, 100.0),
    ],
)
def test_compute_curtailment_target(
    baseline: float, reduction_pct: float, duration: float, expected: float
) -> None:
    result = compute_curtailment_target(baseline, reduction_pct, duration)
    assert result == pytest.approx(expected)


def test_compute_curtailment_target_invalid_pct() -> None:
    with pytest.raises(ValueError):
        compute_curtailment_target(100.0, 110.0, 1.0)


def test_compute_curtailment_target_negative_duration() -> None:
    with pytest.raises(ValueError):
        compute_curtailment_target(100.0, 10.0, -1.0)


# ---------------------------------------------------------------------------
# schedule_dr_event
# ---------------------------------------------------------------------------


def test_schedule_dr_event_returns_event() -> None:
    evt = schedule_dr_event("ev1", DREventType.ECONOMIC, 10, 2, 50.0)
    assert isinstance(evt, DREvent)
    assert evt.event_id == "ev1"


def test_schedule_dr_event_invalid_hour() -> None:
    with pytest.raises(ValueError):
        schedule_dr_event("e", DREventType.ECONOMIC, 25, 1, 50.0)


def test_schedule_dr_event_invalid_duration() -> None:
    with pytest.raises(ValueError):
        schedule_dr_event("e", DREventType.ECONOMIC, 10, 0, 50.0)


@pytest.mark.parametrize("event_type", list(DREventType))
def test_schedule_dr_event_all_types(event_type: DREventType) -> None:
    evt = schedule_dr_event("e", event_type, 8, 1, 10.0)
    assert evt.event_type == event_type


# ---------------------------------------------------------------------------
# Extra coverage
# ---------------------------------------------------------------------------


def test_dr_event_to_dict_includes_end_hour() -> None:
    evt = DREvent(
        "e1", DREventType.ECONOMIC, start_hour=8, duration_hours=2, target_reduction_kw=50.0
    )
    d = evt.to_dict()
    assert d["end_hour"] == 10


def test_dr_participant_opt_out_twice_increments() -> None:
    p = DRParticipant("cust1", baseline_kw=100.0)
    p.opt_out()
    p.opt_out()
    assert p.opt_outs == 2


def test_dr_participant_to_dict_capable_reduction() -> None:
    p = DRParticipant("cust1", baseline_kw=100.0, reduction_capability_pct=20.0)
    d = p.to_dict()
    assert "capable_reduction_kw" in d
    assert d["capable_reduction_kw"] == pytest.approx(20.0)


def test_dr_program_enrolled_count() -> None:
    prog = DRProgram("test")
    prog.add_participant(DRParticipant("c1", enrolled=True))
    prog.add_participant(DRParticipant("c2", enrolled=False))
    assert prog.enrolled_count == 1


def test_dr_program_coverage_ratio_zero_target() -> None:
    prog = DRProgram("test")
    evt = DREvent("e", DREventType.EMERGENCY, 10, 1, target_reduction_kw=0.0)
    assert prog.coverage_ratio(evt) == pytest.approx(1.0)
