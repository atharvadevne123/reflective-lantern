"""Extended priority rules tests for Ticket-Oracle — batch 5."""

from __future__ import annotations

import pytest

from app.priority_rules import (
    P1_KEYWORDS,
    apply_priority_rules,
    estimate_resolution_hours,
    severity_label,
)


@pytest.mark.parametrize("keyword", list(P1_KEYWORDS)[:5])
def test_p1_keyword_triggers_override(keyword: str):
    prediction = {"priority": "P3", "sla_breach_risk": 0.1}
    payload = {"description": f"We have a {keyword} in production", "customer_tier": "Silver"}
    result = apply_priority_rules(prediction, payload)
    assert result["priority"] == "P1"


def test_gold_tier_outage_triggers_p1():
    prediction = {"priority": "P3", "sla_breach_risk": 0.2}
    payload = {"description": "minor slowdown", "customer_tier": "Gold", "incident_type": "outage"}
    result = apply_priority_rules(prediction, payload)
    assert result["priority"] == "P1"
    assert result.get("rule_override") == "deterministic_p1_rule"


def test_silver_tier_outage_no_keyword_no_override():
    prediction = {"priority": "P3", "sla_breach_risk": 0.1}
    payload = {
        "description": "minor slowdown",
        "customer_tier": "Silver",
        "incident_type": "outage",
    }
    result = apply_priority_rules(prediction, payload)
    assert result["priority"] == "P3"


def test_p1_already_set_no_override_key_added():
    prediction = {"priority": "P1", "sla_breach_risk": 0.95}
    payload = {"description": "production down", "customer_tier": "Gold"}
    result = apply_priority_rules(prediction, payload)
    assert result.get("rule_override") is None


def test_sla_breach_risk_boosted_to_at_least_0_9_on_override():
    prediction = {"priority": "P3", "sla_breach_risk": 0.1}
    payload = {"description": "outage detected on main cluster", "customer_tier": "Bronze"}
    result = apply_priority_rules(prediction, payload)
    assert result["sla_breach_risk"] >= 0.9


@pytest.mark.parametrize(
    "priority,expected",
    [
        ("P1", "Critical"),
        ("P2", "High"),
        ("P3", "Medium"),
        ("P4", "Low"),
        ("P5", "Unknown"),
        ("", "Unknown"),
    ],
)
def test_severity_label_known_and_unknown(priority: str, expected: str):
    assert severity_label(priority) == expected


def test_estimate_resolution_hours_p1_no_load():
    hours = estimate_resolution_hours("P1", agent_load=0.0)
    assert hours == pytest.approx(1.0, abs=0.01)


def test_estimate_resolution_hours_p4_no_load():
    hours = estimate_resolution_hours("P4", agent_load=0.0)
    assert hours == pytest.approx(72.0, abs=0.01)


def test_estimate_resolution_hours_increases_with_high_load():
    low_load = estimate_resolution_hours("P2", agent_load=0.3)
    high_load = estimate_resolution_hours("P2", agent_load=0.9)
    assert high_load > low_load


def test_estimate_resolution_hours_no_multiplier_below_70pct_load():
    base = estimate_resolution_hours("P3", agent_load=0.0)
    at_threshold = estimate_resolution_hours("P3", agent_load=0.7)
    assert at_threshold == pytest.approx(base, abs=0.01)


def test_apply_priority_rules_no_description_no_crash():
    prediction = {"priority": "P2", "sla_breach_risk": 0.5}
    result = apply_priority_rules(prediction, {})
    assert "priority" in result
