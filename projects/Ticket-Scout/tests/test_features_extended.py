"""Extended feature engineering tests for Ticket-Scout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    CATEGORY_KEYWORDS,
    PRIORITY_MAP,
    TextFeatureTransformer,
    _category_keyword_scores,
    _clean_text,
    _count_urgency,
)


@pytest.fixture
def transformer() -> TextFeatureTransformer:
    return TextFeatureTransformer(max_tfidf_features=50)


@pytest.fixture
def simple_ticket_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "subject": "VPN not connecting after update",
                "body": "VPN drops every 10 minutes. Blocking remote work.",
                "priority": "high",
                "created_hour": 9,
                "created_dow": 1,
                "org_size": 500,
                "lag_resolution_hours": 8.0,
                "rolling_breach_rate": 0.15,
            }
        ]
    )


def test_clean_text_lowercases(simple_ticket_df):
    result = _clean_text("HELLO WORLD")
    assert result == result.lower()


def test_clean_text_removes_special_chars():
    result = _clean_text("Hello, World! #Test@2024")
    assert "," not in result and "!" not in result and "@" not in result


def test_clean_text_collapses_whitespace():
    result = _clean_text("hello   world   test")
    assert "  " not in result


def test_count_urgency_zero_for_normal_text():
    count = _count_urgency("Please help me find a file")
    assert count == 0


def test_count_urgency_counts_keywords():
    count = _count_urgency("URGENT: system down, cannot login, emergency access needed")
    assert count >= 3


def test_category_keyword_scores_returns_all_categories():
    scores = _category_keyword_scores("vpn network connection failed")
    for cat in CATEGORY_KEYWORDS:
        assert f"kw_{cat}" in scores


def test_category_keyword_scores_network_detected():
    scores = _category_keyword_scores("vpn network wifi internet")
    assert scores["kw_network"] >= 3


def test_priority_map_covers_all_levels():
    for level in ["low", "medium", "high", "critical"]:
        assert level in PRIORITY_MAP


def test_priority_map_ordered():
    assert PRIORITY_MAP["low"] < PRIORITY_MAP["medium"]
    assert PRIORITY_MAP["medium"] < PRIORITY_MAP["high"]
    assert PRIORITY_MAP["high"] < PRIORITY_MAP["critical"]


def test_transformer_fit_returns_self(transformer, simple_ticket_df):
    result = transformer.fit(simple_ticket_df)
    assert result is transformer


def test_transformer_transform_returns_array(transformer, simple_ticket_df):
    transformer.fit(simple_ticket_df)
    result = transformer.transform(simple_ticket_df)
    assert isinstance(result, np.ndarray)


def test_transformer_transform_no_nan(transformer, simple_ticket_df):
    transformer.fit(simple_ticket_df)
    result = transformer.transform(simple_ticket_df)
    assert not np.isnan(result).any()


def test_transformer_transform_multiple_rows(transformer):
    df = pd.DataFrame(
        [
            {
                "subject": "Password reset needed",
                "body": "Account locked.",
                "priority": "critical",
                "created_hour": 8,
                "created_dow": 0,
                "org_size": 200,
                "lag_resolution_hours": 2.0,
                "rolling_breach_rate": 0.4,
            },
            {
                "subject": "Laptop screen flickering",
                "body": "Screen issue.",
                "priority": "medium",
                "created_hour": 10,
                "created_dow": 2,
                "org_size": 750,
                "lag_resolution_hours": 8.0,
                "rolling_breach_rate": 0.1,
            },
        ]
    )
    transformer.fit(df)
    result = transformer.transform(df)
    assert result.shape[0] == 2


@pytest.mark.parametrize(
    "text,expected_count",
    [
        ("urgent system down emergency", 3),
        ("no keywords here", 0),
        ("cannot access account locked blocked", 3),
    ],
)
def test_count_urgency_parametrized(text, expected_count):
    count = _count_urgency(text)
    assert count >= expected_count
