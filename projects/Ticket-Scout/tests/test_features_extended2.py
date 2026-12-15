"""Extended tests for Ticket-Scout feature engineering pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    CATEGORY_KEYWORDS,
    PRIORITY_MAP,
    URGENCY_KEYWORDS,
    _category_keyword_scores,
    _clean_text,
    _count_urgency,
    extract_structured_features,
)

# ---------------------------------------------------------------------------
# _clean_text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Hello World!", "hello world"),
        ("URGENT: fix it NOW!!!", "urgent fix it now"),
        ("   spaces   around  ", "spaces around"),
        ("no-punct-here", "no punct here"),
        ("123 numbers 456", "123 numbers 456"),
        ("", ""),
    ],
)
def test_clean_text(raw, expected):
    assert _clean_text(raw) == expected


def test_clean_text_preserves_alphanumeric():
    result = _clean_text("ticket#123 & order/456")
    assert "#" not in result
    assert "&" not in result
    assert "/" not in result


# ---------------------------------------------------------------------------
# _count_urgency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected_min",
    [
        ("urgent asap broken", 3),
        ("no keywords here", 0),
        ("critical outage emergency", 3),
        ("failed error cannot connect", 3),
    ],
)
def test_count_urgency(text, expected_min):
    count = _count_urgency(text)
    assert count >= expected_min


def test_count_urgency_case_insensitive():
    assert _count_urgency("URGENT") == _count_urgency("urgent")


def test_count_urgency_empty():
    assert _count_urgency("") == 0


# ---------------------------------------------------------------------------
# PRIORITY_MAP completeness
# ---------------------------------------------------------------------------


def test_priority_map_keys():
    assert set(PRIORITY_MAP.keys()) == {"low", "medium", "high", "critical"}


def test_priority_map_ordering():
    assert PRIORITY_MAP["low"] < PRIORITY_MAP["medium"]
    assert PRIORITY_MAP["medium"] < PRIORITY_MAP["high"]
    assert PRIORITY_MAP["high"] < PRIORITY_MAP["critical"]


# ---------------------------------------------------------------------------
# URGENCY_KEYWORDS
# ---------------------------------------------------------------------------


def test_urgency_keywords_nonempty():
    assert len(URGENCY_KEYWORDS) > 0
    for kw in URGENCY_KEYWORDS:
        assert isinstance(kw, str) and len(kw) > 0


# ---------------------------------------------------------------------------
# _category_keyword_scores
# ---------------------------------------------------------------------------


def test_category_keyword_scores_keys():
    scores = _category_keyword_scores("vpn connection issue")
    for cat in CATEGORY_KEYWORDS:
        assert f"kw_{cat}" in scores


def test_category_keyword_scores_network():
    scores = _category_keyword_scores("vpn and firewall issue")
    assert scores["kw_network"] >= 2


def test_category_keyword_scores_no_match():
    scores = _category_keyword_scores("completely unrelated text xyz")
    assert all(v == 0 for v in scores.values())


# ---------------------------------------------------------------------------
# extract_structured_features
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "subject": ["Urgent VPN broken", "Password reset needed", "Laptop screen flickering"],
            "body": [
                "Cannot connect to VPN, outage!",
                "Login access locked, permission denied",
                "Monitor hardware issue, keyboard broken",
            ],
            "priority": ["high", "medium", "low"],
            "created_hour": [9, 18, 7],
            "created_dow": [1, 5, 6],
            "org_size": [100, 500, 1000],
        }
    )


def test_extract_structured_features_shape(sample_df):
    result = extract_structured_features(sample_df)
    assert result.shape[0] == len(sample_df)
    assert "text_length" in result.columns
    assert "urgency_score" in result.columns
    assert "priority_num" in result.columns


def test_extract_structured_features_priority_num(sample_df):
    result = extract_structured_features(sample_df)
    assert result.loc[0, "priority_num"] == PRIORITY_MAP["high"]
    assert result.loc[1, "priority_num"] == PRIORITY_MAP["medium"]
    assert result.loc[2, "priority_num"] == PRIORITY_MAP["low"]


def test_extract_structured_features_after_hours(sample_df):
    result = extract_structured_features(sample_df)
    # hour 9 → not after hours
    assert result.loc[0, "is_after_hours"] == 0
    # hour 18 → after hours
    assert result.loc[1, "is_after_hours"] == 1
    # hour 7 → before 8am → after hours
    assert result.loc[2, "is_after_hours"] == 1


def test_extract_structured_features_weekend(sample_df):
    result = extract_structured_features(sample_df)
    assert result.loc[0, "is_weekend"] == 0  # dow 1
    assert result.loc[1, "is_weekend"] == 1  # dow 5
    assert result.loc[2, "is_weekend"] == 1  # dow 6


def test_extract_structured_features_urgency_x_priority(sample_df):
    result = extract_structured_features(sample_df)
    for i in result.index:
        expected = result.loc[i, "urgency_score"] * result.loc[i, "priority_num"]
        assert result.loc[i, "urgency_x_priority"] == expected


def test_extract_structured_features_no_nulls(sample_df):
    result = extract_structured_features(sample_df)
    assert result.isnull().sum().sum() == 0


def test_extract_structured_features_org_size_log(sample_df):
    result = extract_structured_features(sample_df)
    assert result.loc[0, "org_size_log"] == pytest.approx(np.log1p(100))


def test_extract_structured_features_missing_priority():
    df = pd.DataFrame(
        {
            "subject": ["test"],
            "body": ["body text"],
            "priority": [None],
        }
    )
    result = extract_structured_features(df)
    assert result.loc[0, "priority_num"] == PRIORITY_MAP["medium"]
