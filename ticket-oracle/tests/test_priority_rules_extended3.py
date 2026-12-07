"""Third batch of extended tests for ticket-oracle priority rules."""

from __future__ import annotations

import pytest

from app.priority_rules import (
    P1_KEYWORDS,
    apply_priority_rules,
    estimate_resolution_hours,
    severity_label,
)


class TestApplyPriorityRulesExtended:
    """Additional edge-case tests for apply_priority_rules."""

    def _base_prediction(self, priority: str = "P3") -> dict:
        return {"priority": priority, "sla_breach_risk": 0.1}

    def test_p1_keyword_production_down(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": "production down immediately"})
        assert result["priority"] == "P1"

    def test_p1_keyword_outage(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": "Complete outage detected"})
        assert result["priority"] == "P1"

    def test_p1_keyword_case_insensitive(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": "RANSOMWARE attack"})
        assert result["priority"] == "P1"

    def test_p1_keyword_mixed_case(self):
        pred = self._base_prediction("P2")
        result = apply_priority_rules(pred, {"description": "Security Breach detected"})
        assert result["priority"] == "P1"

    def test_gold_tier_outage_forces_p1(self):
        pred = self._base_prediction("P2")
        result = apply_priority_rules(
            pred,
            {
                "description": "slow system",
                "customer_tier": "Gold",
                "incident_type": "outage",
            },
        )
        assert result["priority"] == "P1"

    def test_gold_tier_data_loss_forces_p1(self):
        pred = self._base_prediction("P2")
        result = apply_priority_rules(
            pred,
            {
                "description": "some issue",
                "customer_tier": "Gold",
                "incident_type": "data_loss",
            },
        )
        assert result["priority"] == "P1"

    def test_gold_tier_non_p1_incident_no_override(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(
            pred,
            {
                "description": "slow query",
                "customer_tier": "Gold",
                "incident_type": "performance",
            },
        )
        assert result["priority"] == "P3"

    def test_silver_tier_outage_no_override(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(
            pred,
            {
                "description": "slow query",
                "customer_tier": "Silver",
                "incident_type": "outage",
            },
        )
        assert result["priority"] == "P3"

    def test_already_p1_no_redundant_override(self):
        pred = {"priority": "P1", "sla_breach_risk": 0.95}
        result = apply_priority_rules(pred, {"description": "production down"})
        assert result["priority"] == "P1"
        assert result.get("rule_override") is None

    def test_rule_override_set_on_forced(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": "data loss event"})
        assert result.get("rule_override") == "deterministic_p1_rule"

    def test_sla_breach_risk_elevated(self):
        pred = {"priority": "P3", "sla_breach_risk": 0.1}
        result = apply_priority_rules(pred, {"description": "breach detected"})
        assert result["sla_breach_risk"] >= 0.9

    def test_sla_breach_risk_already_high_preserved(self):
        pred = {"priority": "P3", "sla_breach_risk": 0.99}
        result = apply_priority_rules(pred, {"description": "outage"})
        assert result["sla_breach_risk"] >= 0.9

    def test_no_description_no_override(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {})
        assert result["priority"] == "P3"

    def test_empty_description_no_override(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": ""})
        assert result["priority"] == "P3"

    def test_returns_prediction_dict(self):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": "normal ticket"})
        assert isinstance(result, dict)

    @pytest.mark.parametrize("keyword", list(P1_KEYWORDS)[:5])
    def test_each_p1_keyword_triggers_override(self, keyword):
        pred = self._base_prediction("P3")
        result = apply_priority_rules(pred, {"description": f"Issue: {keyword}"})
        assert result["priority"] == "P1"

    def test_description_substring_match(self):
        pred = self._base_prediction("P2")
        result = apply_priority_rules(pred, {"description": "We have outage of the main service"})
        assert result["priority"] == "P1"


class TestSeverityLabelExtended:
    @pytest.mark.parametrize(
        "priority,expected",
        [
            ("P1", "Critical"),
            ("P2", "High"),
            ("P3", "Medium"),
            ("P4", "Low"),
            ("P5", "Unknown"),
            ("", "Unknown"),
            ("unknown", "Unknown"),
        ],
    )
    def test_all_priorities(self, priority, expected):
        assert severity_label(priority) == expected

    def test_returns_string(self):
        assert isinstance(severity_label("P1"), str)

    def test_case_sensitive(self):
        assert severity_label("p1") == "Unknown"


class TestEstimateResolutionHours:
    def test_p1_low_load(self):
        result = estimate_resolution_hours("P1", 0.3)
        assert result == pytest.approx(1.0)

    def test_p2_low_load(self):
        result = estimate_resolution_hours("P2", 0.3)
        assert result == pytest.approx(4.0)

    def test_p3_low_load(self):
        result = estimate_resolution_hours("P3", 0.3)
        assert result == pytest.approx(24.0)

    def test_p4_low_load(self):
        result = estimate_resolution_hours("P4", 0.3)
        assert result == pytest.approx(72.0)

    def test_high_load_increases_estimate(self):
        low = estimate_resolution_hours("P1", 0.3)
        high = estimate_resolution_hours("P1", 0.9)
        assert high > low

    def test_load_at_threshold_no_multiplier(self):
        result = estimate_resolution_hours("P1", 0.7)
        assert result == pytest.approx(1.0)

    def test_full_load_multiplier(self):
        result = estimate_resolution_hours("P1", 1.0)
        assert result > 1.0

    def test_negative_load_no_error(self):
        result = estimate_resolution_hours("P1", -0.5)
        assert result == pytest.approx(1.0)

    def test_unknown_priority_uses_default(self):
        result = estimate_resolution_hours("P9", 0.3)
        assert result == pytest.approx(24.0)

    def test_returns_float(self):
        assert isinstance(estimate_resolution_hours("P2", 0.5), float)

    @pytest.mark.parametrize("load", [0.0, 0.5, 0.7, 0.8, 0.9, 1.0])
    def test_various_load_levels(self, load):
        result = estimate_resolution_hours("P2", load)
        assert result >= 4.0
