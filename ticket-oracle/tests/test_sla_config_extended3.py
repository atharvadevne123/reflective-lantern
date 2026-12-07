"""Third batch of extended tests for ticket-oracle SLA configuration."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.sla_config import (
    sla_deadline,
    sla_summary,
    time_to_breach,
)


class TestSlaDeadlineExtended:
    """Additional tests for sla_deadline calculations."""

    def test_p1_gold_tier_half_hour(self):
        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
        result = sla_deadline("P1", "Gold", created_at=base)
        expected = base + timedelta(hours=0.5)
        assert result == expected

    def test_p1_standard_tier_one_hour(self):
        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
        result = sla_deadline("P1", "Standard", created_at=base)
        expected = base + timedelta(hours=1.0)
        assert result == expected

    def test_p4_bronze_tier(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = sla_deadline("P4", "Bronze", created_at=base)
        expected = base + timedelta(hours=72 * 1.25)
        assert result == expected

    def test_p2_silver_tier(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = sla_deadline("P2", "Silver", created_at=base)
        expected = base + timedelta(hours=4 * 0.75)
        assert result == expected

    def test_unknown_priority_uses_24h_default(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = sla_deadline("P9", "Standard", created_at=base)
        expected = base + timedelta(hours=24.0)
        assert result == expected

    def test_unknown_tier_uses_1x_multiplier(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        result = sla_deadline("P1", "Platinum", created_at=base)
        expected = base + timedelta(hours=1.0)
        assert result == expected

    def test_naive_datetime_given_utc_tzinfo(self):
        base = datetime(2026, 1, 1, 0, 0, 0)  # no tzinfo
        result = sla_deadline("P1", "Standard", created_at=base)
        assert result.tzinfo is not None

    def test_default_created_at_is_now(self):
        before = datetime.now(tz=UTC)
        result = sla_deadline("P3", "Standard")
        after = datetime.now(tz=UTC)
        assert before <= result - timedelta(hours=24) <= after

    def test_deadline_in_future(self):
        base = datetime.now(tz=UTC)
        result = sla_deadline("P1", "Standard", created_at=base)
        assert result > base

    def test_returns_datetime_object(self):
        result = sla_deadline("P2", "Gold")
        assert isinstance(result, datetime)

    @pytest.mark.parametrize(
        "priority,tier,expected_hours",
        [
            ("P1", "Gold", 0.5),
            ("P1", "Standard", 1.0),
            ("P2", "Gold", 2.0),
            ("P2", "Silver", 3.0),
            ("P3", "Standard", 24.0),
            ("P4", "Bronze", 90.0),
        ],
    )
    def test_all_priority_tier_combinations(self, priority, tier, expected_hours):
        base = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC)
        result = sla_deadline(priority, tier, created_at=base)
        expected = base + timedelta(hours=expected_hours)
        assert result == expected


class TestTimeToBreach:
    """Tests for time_to_breach function."""

    def test_zero_age_full_window(self):
        result = time_to_breach("P1", "Standard", 0.0)
        assert result == pytest.approx(60.0)

    def test_exactly_at_breach(self):
        result = time_to_breach("P1", "Standard", 60.0)
        assert result == pytest.approx(0.0)

    def test_already_breached_negative(self):
        result = time_to_breach("P1", "Standard", 90.0)
        assert result < 0

    def test_p4_standard_window_minutes(self):
        result = time_to_breach("P4", "Standard", 0.0)
        assert result == pytest.approx(72 * 60)

    def test_gold_multiplier_reduces_window(self):
        p1_standard = time_to_breach("P1", "Standard", 0.0)
        p1_gold = time_to_breach("P1", "Gold", 0.0)
        assert p1_gold < p1_standard

    def test_bronze_multiplier_increases_window(self):
        p1_standard = time_to_breach("P1", "Standard", 0.0)
        p1_bronze = time_to_breach("P1", "Bronze", 0.0)
        assert p1_bronze > p1_standard

    def test_returns_float(self):
        result = time_to_breach("P2", "Gold", 60.0)
        assert isinstance(result, float)

    @pytest.mark.parametrize(
        "priority,tier,age_minutes",
        [
            ("P1", "Gold", 10.0),
            ("P2", "Silver", 100.0),
            ("P3", "Standard", 1000.0),
            ("P4", "Bronze", 5000.0),
        ],
    )
    def test_various_combinations(self, priority, tier, age_minutes):
        result = time_to_breach(priority, tier, age_minutes)
        assert isinstance(result, float)


class TestSlaSummaryExtended:
    """Extended tests for sla_summary function."""

    def test_has_all_required_keys(self):
        result = sla_summary("P2", "Gold", 60.0)
        required_keys = {
            "priority",
            "customer_tier",
            "sla_window_hours",
            "minutes_remaining",
            "breached",
        }
        assert required_keys.issubset(set(result.keys()))

    def test_priority_in_result(self):
        result = sla_summary("P1", "Standard", 0.0)
        assert result["priority"] == "P1"

    def test_tier_in_result(self):
        result = sla_summary("P1", "Gold", 0.0)
        assert result["customer_tier"] == "Gold"

    def test_not_breached_when_young(self):
        result = sla_summary("P4", "Standard", 0.0)
        assert result["breached"] is False

    def test_breached_when_old(self):
        result = sla_summary("P1", "Standard", 999.0)
        assert result["breached"] is True

    def test_at_exactly_breach_not_breached(self):
        result = sla_summary("P1", "Standard", 60.0)
        assert result["minutes_remaining"] == pytest.approx(0.0)
        assert result["breached"] is False

    def test_sla_window_hours_correct(self):
        result = sla_summary("P1", "Gold", 0.0)
        assert result["sla_window_hours"] == pytest.approx(0.5)

    def test_minutes_remaining_decreasing_with_age(self):
        young = sla_summary("P2", "Standard", 10.0)
        old = sla_summary("P2", "Standard", 200.0)
        assert young["minutes_remaining"] > old["minutes_remaining"]

    def test_breached_flag_is_bool(self):
        result = sla_summary("P2", "Gold", 0.0)
        assert isinstance(result["breached"], bool)
