"""Extended data generation tests for Claim-Cast."""

from __future__ import annotations

import pytest

from app.data import generate_claim_dict, generate_claims


def test_generate_claims_returns_tuple():
    result = generate_claims(n=50)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_generate_claims_dataframe_length():
    df, y = generate_claims(n=100)
    assert len(df) == 100
    assert len(y) == 100


def test_generate_claims_has_required_columns():
    df, _ = generate_claims(n=50)
    for col in ["claim_age_days", "policy_limit", "claimed_amount", "policy_type"]:
        assert col in df.columns


def test_generate_claims_non_negative_claim_age():
    df, _ = generate_claims(n=100)
    assert (df["claim_age_days"] >= 0).all()


def test_generate_claims_positive_policy_limit():
    df, _ = generate_claims(n=100)
    assert (df["policy_limit"] > 0).all()


def test_generate_claims_positive_claimed_amount():
    df, _ = generate_claims(n=100)
    assert (df["claimed_amount"] > 0).all()


def test_generate_claims_valid_policy_types():
    df, _ = generate_claims(n=100)
    valid_types = {"home", "auto", "life", "commercial"}
    assert set(df["policy_type"].unique()).issubset(valid_types)


def test_generate_claims_geo_risk_in_range():
    df, _ = generate_claims(n=100)
    assert (df["geo_risk_tier"] >= 1).all()
    assert (df["geo_risk_tier"] <= 5).all()


def test_generate_claims_labels_valid():
    _, y = generate_claims(n=100)
    assert set(y.unique()).issubset({0, 1, 2, 3})


def test_generate_claims_seed_reproducible():
    df1, y1 = generate_claims(n=50, seed=42)
    df2, y2 = generate_claims(n=50, seed=42)
    assert df1["claimed_amount"].equals(df2["claimed_amount"])
    assert y1.equals(y2)


def test_generate_claims_different_seeds():
    df1, _ = generate_claims(n=50, seed=1)
    df2, _ = generate_claims(n=50, seed=2)
    assert not df1["claimed_amount"].equals(df2["claimed_amount"])


def test_generate_claim_dict_returns_dict():
    result = generate_claim_dict(seed=42)
    assert isinstance(result, dict)


def test_generate_claim_dict_has_claim_id():
    result = generate_claim_dict(seed=42)
    assert "claim_id" in result
    assert result["claim_id"].startswith("CLM-GEN-")


def test_generate_claim_dict_positive_values():
    result = generate_claim_dict(seed=42)
    assert result["claimed_amount"] > 0
    assert result["policy_limit"] > 0
    assert result["policy_tenure_years"] > 0


def test_generate_claim_dict_valid_policy_type():
    result = generate_claim_dict(seed=42)
    assert result["policy_type"] in {"home", "auto", "life", "commercial"}


@pytest.mark.parametrize("n", [10, 50, 200])
def test_generate_claims_various_sizes(n):
    df, y = generate_claims(n=n)
    assert len(df) == n
    assert len(y) == n
