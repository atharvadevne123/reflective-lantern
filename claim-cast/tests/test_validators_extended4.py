"""Extended tests for claim-cast app/validators.py (batch 4)."""

from __future__ import annotations

import pytest

from app.validators import (
    is_high_risk_claim,
    severity_ratio,
    validate_claim_data,
)

_VALID_CLAIM: dict = {
    "claimed_amount": 5000.0,
    "policy_limit": 10000.0,
    "claim_age_days": 30,
    "policy_tenure_years": 2.0,
    "policy_type": "home",
    "geo_risk_tier": 3.0,
}


class TestValidateClaimData:
    def test_valid_claim_no_errors(self) -> None:
        assert validate_claim_data(_VALID_CLAIM) == []

    def test_zero_claimed_amount_error(self) -> None:
        claim = dict(_VALID_CLAIM, claimed_amount=0)
        errors = validate_claim_data(claim)
        assert any("claimed_amount" in e for e in errors)

    def test_negative_claimed_amount_error(self) -> None:
        claim = dict(_VALID_CLAIM, claimed_amount=-100.0)
        errors = validate_claim_data(claim)
        assert any("claimed_amount" in e for e in errors)

    def test_zero_policy_limit_error(self) -> None:
        claim = dict(_VALID_CLAIM, policy_limit=0)
        errors = validate_claim_data(claim)
        assert any("policy_limit" in e for e in errors)

    def test_negative_claim_age_error(self) -> None:
        claim = dict(_VALID_CLAIM, claim_age_days=-1)
        errors = validate_claim_data(claim)
        assert any("claim_age_days" in e for e in errors)

    def test_zero_tenure_error(self) -> None:
        claim = dict(_VALID_CLAIM, policy_tenure_years=0)
        errors = validate_claim_data(claim)
        assert any("policy_tenure_years" in e for e in errors)

    def test_invalid_policy_type_error(self) -> None:
        claim = dict(_VALID_CLAIM, policy_type="pet")
        errors = validate_claim_data(claim)
        assert any("policy_type" in e for e in errors)

    @pytest.mark.parametrize("policy_type", ["home", "auto", "life", "commercial"])
    def test_valid_policy_types(self, policy_type: str) -> None:
        claim = dict(_VALID_CLAIM, policy_type=policy_type)
        errors = validate_claim_data(claim)
        assert not any("policy_type" in e for e in errors)

    def test_geo_risk_below_one_error(self) -> None:
        claim = dict(_VALID_CLAIM, geo_risk_tier=0.5)
        errors = validate_claim_data(claim)
        assert any("geo_risk_tier" in e for e in errors)

    def test_geo_risk_above_five_error(self) -> None:
        claim = dict(_VALID_CLAIM, geo_risk_tier=6.0)
        errors = validate_claim_data(claim)
        assert any("geo_risk_tier" in e for e in errors)

    @pytest.mark.parametrize("geo_risk", [1.0, 3.0, 5.0])
    def test_valid_geo_risk_tiers(self, geo_risk: float) -> None:
        claim = dict(_VALID_CLAIM, geo_risk_tier=geo_risk)
        errors = validate_claim_data(claim)
        assert not any("geo_risk_tier" in e for e in errors)

    def test_uppercase_policy_type_normalised(self) -> None:
        claim = dict(_VALID_CLAIM, policy_type="HOME")
        errors = validate_claim_data(claim)
        assert not any("policy_type" in e for e in errors)


class TestSeverityRatio:
    def test_exact_half(self) -> None:
        assert severity_ratio(5000.0, 10000.0) == pytest.approx(0.5)

    def test_full_claim(self) -> None:
        assert severity_ratio(10000.0, 10000.0) == pytest.approx(1.0)

    def test_over_limit_capped_at_one(self) -> None:
        assert severity_ratio(15000.0, 10000.0) == pytest.approx(1.0)

    def test_zero_policy_limit(self) -> None:
        assert severity_ratio(5000.0, 0.0) == pytest.approx(0.0)

    def test_negative_policy_limit(self) -> None:
        assert severity_ratio(5000.0, -1.0) == pytest.approx(0.0)

    def test_zero_claimed_amount(self) -> None:
        assert severity_ratio(0.0, 10000.0) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "claimed,limit,expected",
        [
            (1000.0, 10000.0, 0.1),
            (2500.0, 10000.0, 0.25),
            (10000.0, 10000.0, 1.0),
        ],
    )
    def test_parametrised_ratios(
        self, claimed: float, limit: float, expected: float
    ) -> None:
        assert severity_ratio(claimed, limit) == pytest.approx(expected)


class TestIsHighRiskClaim:
    def test_high_severity_ratio_is_high_risk(self) -> None:
        assert is_high_risk_claim(7000.0, 10000.0, 0) is True

    def test_many_prior_claims_is_high_risk(self) -> None:
        assert is_high_risk_claim(100.0, 10000.0, 4) is True

    def test_low_severity_low_prior_not_high_risk(self) -> None:
        assert is_high_risk_claim(1000.0, 10000.0, 1) is False

    def test_severity_exactly_at_threshold_not_high_risk(self) -> None:
        assert is_high_risk_claim(6000.0, 10000.0, 0) is False

    def test_severity_just_above_threshold(self) -> None:
        assert is_high_risk_claim(6001.0, 10000.0, 0) is True

    def test_prior_claims_exactly_four(self) -> None:
        assert is_high_risk_claim(100.0, 10000.0, 4) is True

    def test_zero_policy_limit_uses_fallback(self) -> None:
        result = is_high_risk_claim(5000.0, 0, 0)
        assert isinstance(result, bool)
