"""Extended tests for claim-cast data generation utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from app.data import generate_claim_dict, generate_claims


class TestGenerateClaimsExtended:
    """Extended tests for the generate_claims function."""

    def test_default_size(self):
        X, y = generate_claims()
        assert len(X) == 500
        assert len(y) == 500

    def test_custom_size(self):
        X, y = generate_claims(n=100)
        assert len(X) == 100
        assert len(y) == 100

    def test_reproducibility_with_seed(self):
        X1, y1 = generate_claims(n=50, seed=0)
        X2, y2 = generate_claims(n=50, seed=0)
        pd.testing.assert_frame_equal(X1, X2)
        pd.testing.assert_series_equal(y1, y2)

    def test_different_seeds_differ(self):
        X1, _ = generate_claims(n=50, seed=1)
        X2, _ = generate_claims(n=50, seed=2)
        assert not X1.equals(X2)

    def test_required_columns_present(self):
        X, _ = generate_claims(n=50)
        expected = {
            "claim_age_days",
            "policy_limit",
            "claimed_amount",
            "num_prior_claims",
            "policy_tenure_years",
            "geo_risk_tier",
            "days_since_last_claim",
            "policy_type",
        }
        assert expected.issubset(set(X.columns))

    def test_target_classes(self):
        _, y = generate_claims(n=500)
        assert set(y.unique()).issubset({0, 1, 2, 3})

    def test_numeric_columns_dtype(self):
        X, _ = generate_claims(n=50)
        numeric_cols = [
            "claim_age_days",
            "policy_limit",
            "claimed_amount",
            "num_prior_claims",
            "policy_tenure_years",
            "geo_risk_tier",
            "days_since_last_claim",
        ]
        for col in numeric_cols:
            assert pd.api.types.is_numeric_dtype(X[col]), f"{col} should be numeric"

    def test_policy_type_values(self):
        X, _ = generate_claims(n=200)
        valid = {"home", "auto", "life", "commercial"}
        assert set(X["policy_type"].unique()).issubset(valid)

    def test_geo_risk_tier_range(self):
        X, _ = generate_claims(n=200)
        assert X["geo_risk_tier"].between(1, 5).all()

    def test_policy_limit_valid_values(self):
        X, _ = generate_claims(n=200)
        valid_limits = {50_000, 100_000, 250_000, 500_000}
        assert set(X["policy_limit"].unique()).issubset(valid_limits)

    def test_claim_age_non_negative(self):
        X, _ = generate_claims(n=200)
        assert (X["claim_age_days"] >= 0).all()

    def test_policy_tenure_positive(self):
        X, _ = generate_claims(n=200)
        assert (X["policy_tenure_years"] > 0).all()

    def test_target_distribution_all_classes(self):
        _, y = generate_claims(n=1000, seed=42)
        # At least 3 of the 4 classes should appear in a large sample
        assert len(y.unique()) >= 3

    @pytest.mark.parametrize("n", [1, 10, 50, 500])
    def test_various_sizes(self, n):
        X, y = generate_claims(n=n)
        assert len(X) == n
        assert len(y) == n


class TestGenerateClaimDictExtended:
    """Extended tests for generate_claim_dict function."""

    def test_returns_dict(self):
        result = generate_claim_dict()
        assert isinstance(result, dict)

    def test_required_keys(self):
        result = generate_claim_dict()
        expected_keys = {
            "claim_id",
            "claim_age_days",
            "policy_limit",
            "claimed_amount",
            "num_prior_claims",
            "policy_tenure_years",
            "geo_risk_tier",
            "days_since_last_claim",
            "policy_type",
        }
        assert expected_keys.issubset(set(result.keys()))

    def test_claim_id_format(self):
        result = generate_claim_dict()
        assert result["claim_id"].startswith("CLM-GEN-")

    def test_policy_type_valid(self):
        for _ in range(10):
            result = generate_claim_dict()
            assert result["policy_type"] in {"home", "auto", "life", "commercial"}

    def test_numeric_fields_are_floats(self):
        result = generate_claim_dict()
        float_keys = [
            "claim_age_days",
            "policy_limit",
            "claimed_amount",
            "num_prior_claims",
            "policy_tenure_years",
            "geo_risk_tier",
            "days_since_last_claim",
        ]
        for k in float_keys:
            assert isinstance(result[k], float), f"{k} should be float"

    def test_reproducible_with_seed(self):
        d1 = generate_claim_dict(seed=99)
        d2 = generate_claim_dict(seed=99)
        assert d1["claim_age_days"] == d2["claim_age_days"]
        assert d1["policy_type"] == d2["policy_type"]

    def test_different_seeds_different_results(self):
        d1 = generate_claim_dict(seed=1)
        d2 = generate_claim_dict(seed=2)
        # At least one field should differ between runs
        assert any(d1.get(k) != d2.get(k) for k in ["claim_age_days", "policy_limit"])

    def test_geo_risk_tier_in_range(self):
        for _ in range(20):
            result = generate_claim_dict()
            assert 1 <= result["geo_risk_tier"] <= 5

    def test_claimed_amount_positive(self):
        for _ in range(10):
            result = generate_claim_dict()
            assert result["claimed_amount"] > 0

    def test_no_seed_returns_dict(self):
        result = generate_claim_dict(seed=None)
        assert isinstance(result, dict)
        assert "claim_id" in result
