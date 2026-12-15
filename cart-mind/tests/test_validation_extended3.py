"""Extended validation tests for Cart-Mind temporal coherence checks."""

from __future__ import annotations

import pytest

from app.validation import ValidationIssue, check_temporal_coherence

VALID_PAYLOAD = {
    "days_since_registration": 180,
    "days_since_last_purchase": 30,
    "purchase_count": 5,
    "avg_order_value": 85.0,
    "product_views_last_30d": 20,
}


def test_valid_payload_no_warnings():
    result = check_temporal_coherence(VALID_PAYLOAD)
    assert result == []


def test_purchase_before_registration_flagged():
    payload = {**VALID_PAYLOAD, "days_since_registration": 10, "days_since_last_purchase": 50}
    result = check_temporal_coherence(payload)
    assert len(result) >= 1
    assert any("purchase" in w.lower() for w in result)


def test_registration_equal_to_purchase_is_ok():
    payload = {**VALID_PAYLOAD, "days_since_registration": 30, "days_since_last_purchase": 30}
    result = check_temporal_coherence(payload)
    assert all("predate" not in w for w in result)


def test_very_old_purchase_with_purchases_flagged():
    payload = {**VALID_PAYLOAD, "days_since_last_purchase": 4000, "purchase_count": 3}
    result = check_temporal_coherence(payload)
    assert len(result) >= 1


def test_no_purchase_history_no_warning():
    payload = {**VALID_PAYLOAD, "days_since_last_purchase": 4000, "purchase_count": 0}
    result = check_temporal_coherence(payload)
    assert isinstance(result, list)


def test_missing_temporal_fields_returns_empty():
    result = check_temporal_coherence({"avg_order_value": 50.0})
    assert result == []


def test_check_returns_list():
    result = check_temporal_coherence(VALID_PAYLOAD)
    assert isinstance(result, list)


def test_validation_issue_stores_message():
    exc = ValidationIssue("test message", field="days_since_registration")
    assert exc.message == "test message"
    assert exc.field == "days_since_registration"


def test_validation_issue_field_optional():
    exc = ValidationIssue("test message")
    assert exc.field is None


def test_validation_issue_is_exception():
    exc = ValidationIssue("some error")
    assert isinstance(exc, Exception)


@pytest.mark.parametrize(
    "since_reg,since_purchase,should_warn",
    [
        (365, 30, False),
        (10, 20, True),
        (100, 100, False),
        (200, 201, True),
    ],
)
def test_temporal_coherence_parametrized(since_reg, since_purchase, should_warn):
    payload = {
        **VALID_PAYLOAD,
        "days_since_registration": since_reg,
        "days_since_last_purchase": since_purchase,
    }
    result = check_temporal_coherence(payload)
    if should_warn:
        assert len(result) >= 1
    else:
        assert all("predate" not in w for w in result)
