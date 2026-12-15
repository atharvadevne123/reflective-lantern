"""Extended audit logging tests for Risk-Sense — regulatory compliance edge cases."""

from __future__ import annotations

import json

import pytest

from app.audit import (
    _hash_applicant_id,
    build_audit_record,
    format_audit_record_json,
    log_decision,
)


def test_hash_is_hexadecimal():
    h = _hash_applicant_id("user-999")
    assert all(c in "0123456789abcdef" for c in h)


def test_hash_empty_string_no_error():
    h = _hash_applicant_id("")
    assert len(h) == 16


def test_build_audit_record_risk_score_rounded_to_6dp():
    record = build_audit_record("x", 0.123456789, "medium", "1.0.0", 0.5, "approved")
    assert len(str(record["risk_score"]).split(".")[-1]) <= 6


def test_build_audit_record_decided_at_is_iso_format():
    record = build_audit_record("x", 0.4, "low", "1.0.0", 0.5, "approved")
    from datetime import datetime

    datetime.fromisoformat(record["decided_at"])


def test_build_audit_record_threshold_rounded_to_4dp():
    record = build_audit_record("x", 0.5, "medium", "1.0.0", 0.123456789, "approved")
    assert len(str(record["threshold_used"]).split(".")[-1]) <= 4


def test_build_audit_record_adverse_reasons_preserved():
    reasons = ["high_dti", "short_history", "recent_missed_payment"]
    record = build_audit_record("x", 0.7, "high", "1.0.0", 0.5, "denied", adverse_reasons=reasons)
    assert record["adverse_reasons"] == reasons


def test_format_audit_record_json_no_spaces_between_keys():
    record = build_audit_record("user-1", 0.6, "medium", "1.0.0", 0.5, "denied")
    j = format_audit_record_json(record)
    assert ": " not in j and ", " not in j


def test_format_audit_record_json_round_trips():
    record = build_audit_record("user-2", 0.3, "low", "2.0.0", 0.5, "approved")
    j = format_audit_record_json(record)
    parsed = json.loads(j)
    assert parsed["risk_category"] == "low"
    assert parsed["decision"] == "approved"


def test_log_decision_at_threshold_is_denied():
    record = log_decision("user-3", risk_score=0.5, risk_category="medium", threshold_used=0.5)
    assert record["decision"] == "denied"


def test_log_decision_just_below_threshold_is_approved():
    record = log_decision("user-4", risk_score=0.4999, risk_category="medium", threshold_used=0.5)
    assert record["decision"] == "approved"


def test_log_decision_model_version_in_record():
    record = log_decision("user-5", risk_score=0.3, risk_category="low", model_version="3.1.0")
    assert record["model_version"] == "3.1.0"


def test_log_decision_adverse_reasons_in_record():
    reasons = ["recent_bankruptcy"]
    record = log_decision("user-6", risk_score=0.9, risk_category="very_high", adverse_reasons=reasons)
    assert record["adverse_reasons"] == reasons


@pytest.mark.parametrize(
    "score,threshold,expected",
    [
        (0.3, 0.5, "approved"),
        (0.5, 0.5, "denied"),
        (0.7, 0.5, "denied"),
        (0.0, 0.1, "approved"),
        (1.0, 0.9, "denied"),
    ],
)
def test_log_decision_decision_logic(score: float, threshold: float, expected: str):
    record = log_decision("user-x", risk_score=score, risk_category="test", threshold_used=threshold)
    assert record["decision"] == expected
