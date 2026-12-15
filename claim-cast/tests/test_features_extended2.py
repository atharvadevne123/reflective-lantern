"""Extended tests for claim-cast ActuarialFeatureEngineer."""

from __future__ import annotations

import pandas as pd
import pytest

from app.features import (
    ActuarialFeatureEngineer,
    get_feature_names,
    prepare_input,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "claim_age_days": [5.0, 60.0, 400.0],
            "policy_limit": [100_000.0, 50_000.0, 200_000.0],
            "claimed_amount": [10_000.0, 48_000.0, 5_000.0],
            "num_prior_claims": [0, 2, 5],
            "policy_tenure_years": [3.0, 1.0, 10.0],
            "geo_risk_tier": [1.5, 3.0, 5.0],
            "days_since_last_claim": [200.0, 45.0, 365.0],
            "policy_type": ["home", "auto", "commercial"],
        }
    )


# ---------------------------------------------------------------------------
# ActuarialFeatureEngineer
# ---------------------------------------------------------------------------


def test_feature_engineer_output_columns(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    for col in get_feature_names():
        assert col in result.columns


def test_feature_engineer_shape(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    assert result.shape[0] == 3
    assert result.shape[1] == len(get_feature_names())


def test_feature_engineer_severity_ratio(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    # Row 0: 10000 / (100000 + 1e-9) ≈ 0.1
    assert result["severity_ratio"].iloc[0] == pytest.approx(0.1, rel=1e-4)


def test_feature_engineer_high_frequency_flag(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    # Row 0: prior_claims=0 → 0; Row 2: prior_claims=5 → 1
    assert result["high_frequency_flag"].iloc[0] == 0.0
    assert result["high_frequency_flag"].iloc[2] == 1.0


def test_feature_engineer_recency_flag(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    # Row 1: 45 days < 90 → flag=1; Row 2: 365 days → flag=0
    assert result["recency_flag"].iloc[1] == 1.0
    assert result["recency_flag"].iloc[2] == 0.0


def test_feature_engineer_policy_type_enc(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    assert result["policy_type_enc"].iloc[0] == 0.0  # home
    assert result["policy_type_enc"].iloc[1] == 1.0  # auto
    assert result["policy_type_enc"].iloc[2] == 3.0  # commercial


def test_feature_engineer_no_nulls(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    assert result.isnull().sum().sum() == 0


def test_feature_engineer_log_claimed_nonneg(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    assert (result["log_claimed"] >= 0).all()


def test_feature_engineer_sev_age_interaction(sample_df):
    result = ActuarialFeatureEngineer().fit_transform(sample_df)
    for i in result.index:
        expected = result.loc[i, "severity_ratio"] * result.loc[i, "age_tier"]
        assert result.loc[i, "sev_age_interaction"] == pytest.approx(expected, rel=1e-5)


def test_feature_engineer_defaults_on_missing_cols():
    # Minimal df with only claim_age_days
    df = pd.DataFrame({"claim_age_days": [10.0, 100.0]})
    result = ActuarialFeatureEngineer().fit_transform(df)
    assert result.shape[0] == 2
    assert "severity_ratio" in result.columns


# ---------------------------------------------------------------------------
# get_feature_names
# ---------------------------------------------------------------------------


def test_get_feature_names_returns_list():
    names = get_feature_names()
    assert isinstance(names, list)
    assert len(names) == 12


# ---------------------------------------------------------------------------
# prepare_input
# ---------------------------------------------------------------------------


def test_prepare_input_single_row():
    raw = {"claim_age_days": 5.0, "claimed_amount": 1000.0}
    df = prepare_input(raw)
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 1
    assert df["claim_age_days"].iloc[0] == 5.0
