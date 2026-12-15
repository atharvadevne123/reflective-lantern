"""Extended tests for ticket-oracle app/sla_config.py."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.sla_config import (
    SLA_HOURS,
    TIER_MULTIPLIERS,
    is_critical_breach,
    sla_deadline,
    sla_summary,
    time_to_breach,
)


class TestSlaDeadline:
    def test_p1_gold_shorter_window(self) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        deadline = sla_deadline("P1", "Gold", created_at=created)
        expected_hours = SLA_HOURS["P1"] * TIER_MULTIPLIERS["Gold"]
        assert deadline == created + timedelta(hours=expected_hours)

    def test_p4_bronze_longer_window(self) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        deadline = sla_deadline("P4", "Bronze", created_at=created)
        expected_hours = SLA_HOURS["P4"] * TIER_MULTIPLIERS["Bronze"]
        assert deadline == created + timedelta(hours=expected_hours)

    def test_unknown_priority_uses_default(self) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        deadline = sla_deadline("P9", "Standard", created_at=created)
        assert deadline == created + timedelta(hours=24.0)

    def test_unknown_tier_uses_standard_multiplier(self) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        deadline = sla_deadline("P2", "Platinum", created_at=created)
        assert deadline == created + timedelta(hours=SLA_HOURS["P2"])

    def test_naive_datetime_gets_utc(self) -> None:
        created = datetime(2026, 1, 1, 0, 0)
        deadline = sla_deadline("P2", "Standard", created_at=created)
        assert deadline.tzinfo is not None

    def test_p1_deadline_is_before_p4(self) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        d1 = sla_deadline("P1", "Standard", created_at=created)
        d4 = sla_deadline("P4", "Standard", created_at=created)
        assert d1 < d4

    @pytest.mark.parametrize("priority", ["P1", "P2", "P3", "P4"])
    def test_all_priorities_produce_future_deadline(self, priority: str) -> None:
        created = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
        deadline = sla_deadline(priority, "Standard", created_at=created)
        assert deadline > created


class TestTimeToBreach:
    def test_new_ticket_positive_remaining(self) -> None:
        remaining = time_to_breach("P2", "Standard", 0.0)
        assert remaining == pytest.approx(SLA_HOURS["P2"] * 60.0)

    def test_just_before_breach_positive(self) -> None:
        window_minutes = SLA_HOURS["P1"] * TIER_MULTIPLIERS["Gold"] * 60
        remaining = time_to_breach("P1", "Gold", window_minutes - 1)
        assert remaining > 0.0

    def test_just_after_breach_negative(self) -> None:
        window_minutes = SLA_HOURS["P1"] * TIER_MULTIPLIERS["Gold"] * 60
        remaining = time_to_breach("P1", "Gold", window_minutes + 1)
        assert remaining < 0.0

    def test_exact_breach_zero(self) -> None:
        window_minutes = SLA_HOURS["P3"] * TIER_MULTIPLIERS["Standard"] * 60
        remaining = time_to_breach("P3", "Standard", window_minutes)
        assert remaining == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "priority,tier",
        [("P1", "Gold"), ("P2", "Silver"), ("P3", "Standard"), ("P4", "Bronze")],
    )
    def test_all_combos_return_float(self, priority: str, tier: str) -> None:
        result = time_to_breach(priority, tier, 10.0)
        assert isinstance(result, float)


class TestIsCriticalBreach:
    def test_p1_breached_is_critical(self) -> None:
        window = SLA_HOURS["P1"] * 60 + 10
        assert is_critical_breach("P1", "Standard", window) is True

    def test_p4_breached_not_critical(self) -> None:
        window = SLA_HOURS["P4"] * 60 + 10
        assert is_critical_breach("P4", "Standard", window) is False

    def test_p2_not_breached_not_critical(self) -> None:
        assert is_critical_breach("P2", "Standard", 0.0) is False

    def test_custom_critical_priorities(self) -> None:
        window = SLA_HOURS["P3"] * 60 + 10
        assert is_critical_breach("P3", "Standard", window, critical_priorities=("P3",)) is True


class TestSlaSummary:
    def test_has_all_keys(self) -> None:
        summary = sla_summary("P2", "Standard", 10.0)
        for key in (
            "priority",
            "customer_tier",
            "sla_window_hours",
            "minutes_remaining",
            "breached",
        ):
            assert key in summary

    def test_not_breached_when_young(self) -> None:
        summary = sla_summary("P4", "Standard", 0.0)
        assert summary["breached"] is False

    def test_breached_when_old(self) -> None:
        window = SLA_HOURS["P1"] * 60 + 100
        summary = sla_summary("P1", "Standard", window)
        assert summary["breached"] is True

    def test_priority_in_summary(self) -> None:
        summary = sla_summary("P3", "Gold", 5.0)
        assert summary["priority"] == "P3"
        assert summary["customer_tier"] == "Gold"
