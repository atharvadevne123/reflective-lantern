"""Extended tests for claim-cast input validation utilities."""

from __future__ import annotations

import pytest

from app.validators import is_high_risk_claim, validate_claim_data


def _base_data() -> dict:
    return {
        "claimed_amount": 25000.0,
        "policy_limit": 100000.0,
        "claim_age_days": 15.0,
        "policy_tenure_years": 3.0,
        "policy_type": "auto",
        "geo_risk_tier": 2.5,
    }


class TestValidateClaimDataExtended:
    """Extended validation edge cases."""

    def test_zero_claimed_amount_invalid(self):
        data = {**_base_data(), "claimed_amount": 0}
        errors = validate_claim_data(data)
        assert any("claimed_amount" in e for e in errors)

    def test_zero_policy_limit_invalid(self):
        data = {**_base_data(), "policy_limit": 0}
        errors = validate_claim_data(data)
        assert any("policy_limit" in e for e in errors)

    def test_negative_policy_limit_invalid(self):
        data = {**_base_data(), "policy_limit": -50000}
        errors = validate_claim_data(data)
        assert any("policy_limit" in e for e in errors)

    def test_zero_claim_age_valid(self):
        data = {**_base_data(), "claim_age_days": 0}
        errors = validate_claim_data(data)
        assert all("claim_age_days" not in e for e in errors)

    def test_negative_claim_age_invalid(self):
        data = {**_base_data(), "claim_age_days": -1}
        errors = validate_claim_data(data)
        assert any("claim_age_days" in e for e in errors)

    def test_zero_policy_tenure_invalid(self):
        data = {**_base_data(), "policy_tenure_years": 0}
        errors = validate_claim_data(data)
        assert any("policy_tenure_years" in e for e in errors)

    def test_negative_policy_tenure_invalid(self):
        data = {**_base_data(), "policy_tenure_years": -2.0}
        errors = validate_claim_data(data)
        assert any("policy_tenure_years" in e for e in errors)

    @pytest.mark.parametrize("policy_type", ["home", "auto", "life", "commercial"])
    def test_all_valid_policy_types(self, policy_type):
        data = {**_base_data(), "policy_type": policy_type}
        errors = validate_claim_data(data)
        assert all("policy_type" not in e for e in errors)

    @pytest.mark.parametrize("policy_type", ["HEALTH", "pet", "travel", ""])
    def test_invalid_policy_types(self, policy_type):
        data = {**_base_data(), "policy_type": policy_type}
        errors = validate_claim_data(data)
        assert any("policy_type" in e for e in errors)

    def test_policy_type_case_insensitive(self):
        data = {**_base_data(), "policy_type": "AUTO"}
        errors = validate_claim_data(data)
        assert all("policy_type" not in e for e in errors)

    @pytest.mark.parametrize("tier", [1.0, 2.5, 3.0, 4.9, 5.0])
    def test_valid_geo_risk_tiers(self, tier):
        data = {**_base_data(), "geo_risk_tier": tier}
        errors = validate_claim_data(data)
        assert all("geo_risk_tier" not in e for e in errors)

    @pytest.mark.parametrize("tier", [0.0, 0.9, 5.1, 6.0, -1.0])
    def test_invalid_geo_risk_tiers(self, tier):
        data = {**_base_data(), "geo_risk_tier": tier}
        errors = validate_claim_data(data)
        assert any("geo_risk_tier" in e for e in errors)

    def test_multiple_errors_returned(self):
        data = {
            "claimed_amount": -100,
            "policy_limit": -200,
            "claim_age_days": -5,
            "policy_tenure_years": 0,
            "policy_type": "invalid",
            "geo_risk_tier": 10,
        }
        errors = validate_claim_data(data)
        assert len(errors) >= 4

    def test_missing_fields_use_defaults(self):
        errors = validate_claim_data({})
        assert isinstance(errors, list)

    def test_error_messages_are_strings(self):
        data = {**_base_data(), "claimed_amount": -1}
        errors = validate_claim_data(data)
        assert all(isinstance(e, str) for e in errors)

    def test_valid_data_returns_empty_list(self):
        errors = validate_claim_data(_base_data())
        assert errors == []

    def test_extra_fields_ignored(self):
        data = {**_base_data(), "extra_field": "unexpected", "another": 999}
        errors = validate_claim_data(data)
        assert errors == []


class TestIsHighRiskClaimExtended:
    """Extended tests for high-risk heuristic check."""

    def test_exactly_at_threshold_ratio(self):
        result = is_high_risk_claim(60001.0, 100000.0, 0)
        assert result is True

    def test_just_below_threshold_ratio(self):
        result = is_high_risk_claim(59999.0, 100000.0, 0)
        assert result is False

    def test_exactly_four_prior_claims(self):
        result = is_high_risk_claim(10000.0, 100000.0, 4.0)
        assert result is True

    def test_three_prior_claims_not_high_risk(self):
        result = is_high_risk_claim(10000.0, 100000.0, 3.0)
        assert result is False

    def test_zero_policy_limit_handled(self):
        result = is_high_risk_claim(100.0, 0.0, 0)
        assert isinstance(result, bool)

    def test_full_policy_claim_high_risk(self):
        result = is_high_risk_claim(100000.0, 100000.0, 0)
        assert result is True

    @pytest.mark.parametrize(
        "claimed,limit,prior,expected",
        [
            (70000, 100000, 1, True),
            (40000, 100000, 5, True),
            (10000, 100000, 1, False),
            (60001, 100000, 0, True),
            (1000, 50000, 0, False),
            (0, 100000, 10, True),
        ],
    )
    def test_parametrized_high_risk_cases(self, claimed, limit, prior, expected):
        result = is_high_risk_claim(float(claimed), float(limit), float(prior))
        assert result == expected

    def test_very_large_policy_limit(self):
        result = is_high_risk_claim(100.0, 10_000_000.0, 0)
        assert result is False

    def test_returns_bool_type(self):
        result = is_high_risk_claim(50000.0, 100000.0, 2.0)
        assert isinstance(result, bool)
