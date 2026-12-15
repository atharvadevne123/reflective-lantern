"""Extended feature engineering tests for News-Guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    KNOWN_RELIABLE_DOMAINS,
    KNOWN_UNRELIABLE_DOMAINS,
    TextFeatureExtractor,
    build_feature_dataframe,
    compute_feature_hash,
)


@pytest.fixture
def extractor() -> TextFeatureExtractor:
    return TextFeatureExtractor()


@pytest.fixture
def simple_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "headline": "Scientists find cure for cancer",
                "body": "Researchers at MIT published findings in Nature.",
                "source_domain": "nature.com",
                "publication_hour": 10,
                "share_count": 500,
            }
        ]
    )


def test_extractor_returns_numpy_array(extractor, simple_df):
    result = extractor.transform(simple_df)
    assert isinstance(result, np.ndarray)


def test_extractor_dtype_is_float32(extractor, simple_df):
    result = extractor.transform(simple_df)
    assert result.dtype == np.float32


def test_extractor_no_nan_values(extractor, simple_df):
    result = extractor.transform(simple_df)
    assert not np.isnan(result).any()


def test_extractor_multiple_rows(extractor):
    df = pd.DataFrame(
        [
            {
                "headline": "Real news headline from reliable source",
                "body": "Body text.",
                "source_domain": "bbc.com",
            },
            {
                "headline": "SHOCKING FAKE NEWS YOU WONT BELIEVE!!!",
                "body": "Fake body.",
                "source_domain": "fake.net",
            },
        ]
    )
    result = extractor.transform(df)
    assert result.shape[0] == 2
    assert result.shape[1] == 13


def test_extractor_caps_ratio_increases_with_caps(extractor):
    df_caps = pd.DataFrame(
        [{"headline": "ALL CAPS HEADLINE", "body": "", "source_domain": "test.com"}]
    )
    df_lower = pd.DataFrame(
        [{"headline": "all lowercase headline", "body": "", "source_domain": "test.com"}]
    )
    caps_result = extractor.transform(df_caps)
    lower_result = extractor.transform(df_lower)
    assert caps_result[0, 1] > lower_result[0, 1]


def test_extractor_reliable_domain_flag(extractor):
    for domain in list(KNOWN_RELIABLE_DOMAINS)[:3]:
        df = pd.DataFrame([{"headline": "Test headline", "body": "", "source_domain": domain}])
        result = extractor.transform(df)
        assert result[0, 10] == 1.0, f"Expected reliable flag for {domain}"


def test_extractor_unreliable_domain_flag(extractor):
    for domain in list(KNOWN_UNRELIABLE_DOMAINS)[:3]:
        df = pd.DataFrame([{"headline": "Test headline", "body": "", "source_domain": domain}])
        result = extractor.transform(df)
        assert result[0, 11] == 1.0, f"Expected unreliable flag for {domain}"


def test_extractor_unknown_domain_has_no_flag(extractor):
    df = pd.DataFrame(
        [{"headline": "Test headline", "body": "", "source_domain": "unknown-domain.xyz"}]
    )
    result = extractor.transform(df)
    assert result[0, 10] == 0.0
    assert result[0, 11] == 0.0


def test_build_feature_dataframe_returns_dataframe(simple_df):
    result = build_feature_dataframe(simple_df)
    assert isinstance(result, pd.DataFrame)


def test_build_feature_dataframe_has_rows(simple_df):
    result = build_feature_dataframe(simple_df)
    assert len(result) > 0


def test_compute_feature_hash_deterministic(simple_df):
    h1 = compute_feature_hash(simple_df.iloc[0])
    h2 = compute_feature_hash(simple_df.iloc[0])
    assert h1 == h2


def test_compute_feature_hash_different_inputs():
    row1 = pd.Series({"headline": "News one", "source_domain": "reuters.com"})
    row2 = pd.Series({"headline": "News two", "source_domain": "fake.com"})
    assert compute_feature_hash(row1) != compute_feature_hash(row2)


def test_compute_feature_hash_returns_string(simple_df):
    h = compute_feature_hash(simple_df.iloc[0])
    assert isinstance(h, str)
    assert len(h) > 0


@pytest.mark.parametrize(
    "headline,expected_min_clickbait",
    [
        ("You Won't Believe This Shocking Secret!!!", 2),
        ("Experts Warn About Breaking Crisis", 1),
        ("Federal Reserve holds rates", 0),
    ],
)
def test_clickbait_score_parametrized(extractor, headline, expected_min_clickbait):
    df = pd.DataFrame([{"headline": headline, "body": "", "source_domain": "test.com"}])
    result = extractor.transform(df)
    assert result[0, 0] >= expected_min_clickbait


def test_extractor_handles_empty_headline(extractor):
    df = pd.DataFrame(
        [{"headline": "", "body": "Some body text here.", "source_domain": "test.com"}]
    )
    result = extractor.transform(df)
    assert result.shape == (1, 13)
    assert not np.isnan(result).any()


def test_extractor_handles_missing_body(extractor):
    df = pd.DataFrame([{"headline": "Valid headline for testing", "source_domain": "test.com"}])
    result = extractor.transform(df)
    assert result.shape == (1, 13)
