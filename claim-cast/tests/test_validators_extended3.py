"""Extended validator tests for Claim-Cast."""

from __future__ import annotations

import pytest

from app.validators import validate_claim_data


VALID_CLAIM = {
    "claim_id": "CLM-001",
    "claim_age_days": 30.0,
    "policy_limit": 100_000.0,
    "claimed_amount": 25_000.0,
    "num_prior_claims": 1.0,
    "policy_tenure_years": 5.0,
    "geo_risk_tier": 2.0,
    "days_since_last_claim": 365.0,
    "policy_type": "home",
}


def test_valid_claim_no_errors():
    errors = validate_claim_data(VALID_CLAIM)
    assert errors == []


def test_negative_claimed_amount():
    claim = {**VALID_CLAIM, "claimed_amount": -1.0}
    errors = validate_claim_data(claim)
    assert any("claimed_amount" in e for e in errors)


def test_zero_claimed_amount():
    claim = {**VALID_CLAIM, "claimed_amount": 0.0}
    errors = validate_claim_data(claim)
    assert any("claimed_amount" in e for e in errors)


def test_zero_policy_limit():
    claim = {**VALID_CLAIM, "policy_limit": 0.0}
    errors = validate_claim_data(claim)
    assert any("policy_limit" in e for e in errors)


def test_negative_claim_age():
    claim = {**VALID_CLAIM, "claim_age_days": -5.0}
    errors = validate_claim_data(claim)
    assert any("claim_age_days" in e for e in errors)


def test_zero_claim_age_is_valid():
    claim = {**VALID_CLAIM, "claim_age_days": 0.0}
    errors = validate_claim_data(claim)
    assert all("claim_age_days" not in e for e in errors)


def test_zero_policy_tenure():
    claim = {**VALID_CLAIM, "policy_tenure_years": 0.0}
    errors = validate_claim_data(claim)
    assert any("policy_tenure_years" in e for e in errors)


def test_invalid_policy_type():
    claim = {**VALID_CLAIM, "policy_type": "unknown_type"}
    errors = validate_claim_data(claim)
    assert any("policy_type" in e for e in errors)


def test_geo_risk_too_low():
    claim = {**VALID_CLAIM, "geo_risk_tier": 0.0}
    errors = validate_claim_data(claim)
    assert any("geo_risk_tier" in e for e in errors)


def test_geo_risk_too_high():
    claim = {**VALID_CLAIM, "geo_risk_tier": 6.0}
    errors = validate_claim_data(claim)
    assert any("geo_risk_tier" in e for e in errors)


def test_geo_risk_boundary_low():
    claim = {**VALID_CLAIM, "geo_risk_tier": 1.0}
    errors = validate_claim_data(claim)
    assert all("geo_risk_tier" not in e for e in errors)


def test_geo_risk_boundary_high():
    claim = {**VALID_CLAIM, "geo_risk_tier": 5.0}
    errors = validate_claim_data(claim)
    assert all("geo_risk_tier" not in e for e in errors)


def test_multiple_errors_returned():
    claim = {**VALID_CLAIM, "claimed_amount": -1.0, "policy_limit": -1.0}
    errors = validate_claim_data(claim)
    assert len(errors) >= 2


def test_returns_list():
    errors = validate_claim_data(VALID_CLAIM)
    assert isinstance(errors, list)


@pytest.mark.parametrize(
    "policy_type",
    ["home", "auto", "life", "commercial"],
)
def test_valid_policy_types_no_error(policy_type):
    claim = {**VALID_CLAIM, "policy_type": policy_type}
    errors = validate_claim_data(claim)
    assert all("policy_type" not in e for e in errors)


@pytest.mark.parametrize(
    "policy_type",
    ["health", "travel", "pet", "unknown"],
)
def test_invalid_policy_types_produce_error(policy_type):
    claim = {**VALID_CLAIM, "policy_type": policy_type}
    errors = validate_claim_data(claim)
    assert any("policy_type" in e for e in errors)
