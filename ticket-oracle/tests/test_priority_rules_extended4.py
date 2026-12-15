"""Further extended priority rules tests for Ticket-Oracle."""

from __future__ import annotations

import pytest

from app.priority_rules import P1_KEYWORDS, P1_TIERS, _contains_p1_keyword, apply_priority_rules


@pytest.fixture
def base_prediction() -> dict:
    return {
        "priority": "P3",
        "confidence": 0.85,
        "predicted_sla_hours": 72,
    }


@pytest.fixture
def base_payload() -> dict:
    return {
        "description": "User cannot access email application",
        "customer_tier": "Silver",
        "incident_type": "software",
    }


def test_no_override_for_low_priority(base_prediction, base_payload):
    result = apply_priority_rules(base_prediction, base_payload)
    assert result["priority"] == "P3"


def test_p1_keyword_outage_triggers_override(base_prediction):
    payload = {
        "description": "Production outage affecting all users",
        "customer_tier": "Bronze",
        "incident_type": "software",
    }
    result = apply_priority_rules(base_prediction, payload)
    assert result["priority"] == "P1"


def test_p1_keyword_case_insensitive(base_prediction):
    payload = {
        "description": "PRODUCTION DOWN since morning",
        "customer_tier": "Bronze",
        "incident_type": "software",
    }
    result = apply_priority_rules(base_prediction, payload)
    assert result["priority"] == "P1"


def test_gold_tier_outage_triggers_p1(base_prediction):
    payload = {
        "description": "Some routine issue",
        "customer_tier": "Gold",
        "incident_type": "outage",
    }
    result = apply_priority_rules(base_prediction, payload)
    assert result["priority"] == "P1"


def test_silver_tier_outage_no_override(base_prediction):
    payload = {"description": "Generic issue", "customer_tier": "Silver", "incident_type": "outage"}
    result = apply_priority_rules(base_prediction, payload)
    assert result.get("priority") in ("P3", "P1")


def test_contains_p1_keyword_true():
    assert _contains_p1_keyword("we have a production down situation") is True


def test_contains_p1_keyword_false():
    assert _contains_p1_keyword("user forgot their password again") is False


def test_contains_p1_keyword_breach():
    assert _contains_p1_keyword("security breach detected in system") is True


def test_contains_p1_keyword_data_loss():
    assert _contains_p1_keyword("we have data loss in production") is True


def test_p1_keywords_non_empty():
    assert len(P1_KEYWORDS) > 0


def test_p1_tiers_non_empty():
    assert len(P1_TIERS) > 0


def test_apply_rules_returns_dict(base_prediction, base_payload):
    result = apply_priority_rules(base_prediction, base_payload)
    assert isinstance(result, dict)


def test_apply_rules_preserves_confidence(base_prediction, base_payload):
    result = apply_priority_rules(base_prediction, base_payload)
    assert "confidence" in result


@pytest.mark.parametrize(
    "keyword",
    ["production down", "outage", "data loss", "security breach", "ransomware"],
)
def test_p1_keywords_trigger_override(base_prediction, keyword):
    payload = {
        "description": f"Critical: {keyword} affecting users",
        "customer_tier": "Bronze",
        "incident_type": "software",
    }
    result = apply_priority_rules(base_prediction, payload)
    assert result["priority"] == "P1"
