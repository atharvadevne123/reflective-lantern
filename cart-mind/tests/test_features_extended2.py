"""Extended tests for cart-mind feature engineering transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    INTERACTION_COLS,
    ITEM_COLS,
    USER_COLS,
    InteractionFeatures,
    RatioFeatures,
)


def _base_row() -> dict:
    return {
        "user_age": 30,
        "purchase_count": 5,
        "avg_order_value": 100.0,
        "days_since_last_purchase": 10,
        "days_since_registration": 365,
        "session_count_7d": 3,
        "cart_abandon_rate": 0.2,
        "item_price": 50.0,
        "item_avg_rating": 4.5,
        "item_review_count": 100,
        "item_inventory_level": 20,
        "item_discount_pct": 0.1,
        "view_count": 10,
        "click_count": 5,
        "wishlist_flag": 1,
        "same_category_purchases": 2,
    }


def _make_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame([_base_row() for _ in range(n)])


class TestColumnConstants:
    def test_user_cols_nonempty(self):
        assert len(USER_COLS) > 0

    def test_item_cols_nonempty(self):
        assert len(ITEM_COLS) > 0

    def test_interaction_cols_nonempty(self):
        assert len(INTERACTION_COLS) > 0

    def test_all_distinct(self):
        all_cols = USER_COLS + ITEM_COLS + INTERACTION_COLS
        assert len(all_cols) == len(set(all_cols))


class TestRatioFeatures:
    def test_adds_price_per_rating(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        assert "price_per_rating" in result.columns

    def test_adds_value_score(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        assert "value_score" in result.columns

    def test_adds_engagement_rate(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        assert "engagement_rate" in result.columns

    def test_adds_purchase_intensity(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        assert "purchase_intensity" in result.columns

    def test_adds_spend_per_purchase(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        assert "spend_per_purchase" in result.columns

    def test_length_preserved(self):
        df = _make_df(10)
        result = RatioFeatures().fit_transform(df)
        assert len(result) == 10

    def test_no_inf_values(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        for col in ["price_per_rating", "value_score", "engagement_rate"]:
            assert not np.isinf(result[col]).any()

    def test_zero_denominator_no_inf(self):
        df = _make_df(1)
        df["view_count"] = 0.0
        result = RatioFeatures().fit_transform(df)
        assert not np.isinf(result["engagement_rate"]).any()

    def test_fit_returns_self(self):
        t = RatioFeatures()
        df = _make_df()
        assert t.fit(df) is t

    def test_original_columns_preserved(self):
        df = _make_df()
        result = RatioFeatures().fit_transform(df)
        for col in df.columns:
            assert col in result.columns


class TestInteractionFeatures:
    def test_adds_affinity_score(self):
        df = _make_df()
        result = InteractionFeatures().fit_transform(df)
        assert "affinity_score" in result.columns

    def test_adds_recency_weight(self):
        df = _make_df()
        result = InteractionFeatures().fit_transform(df)
        assert "recency_weight" in result.columns

    def test_adds_price_sensitivity(self):
        df = _make_df()
        result = InteractionFeatures().fit_transform(df)
        assert "price_sensitivity" in result.columns

    def test_recency_weight_between_0_and_1(self):
        df = _make_df()
        result = InteractionFeatures().fit_transform(df)
        assert (result["recency_weight"] > 0).all()
        assert (result["recency_weight"] <= 1.0).all()

    def test_longer_recency_lower_weight(self):
        df1 = _make_df(1)
        df1["days_since_last_purchase"] = 10
        df2 = _make_df(1)
        df2["days_since_last_purchase"] = 100
        r1 = InteractionFeatures().fit_transform(df1)["recency_weight"].iloc[0]
        r2 = InteractionFeatures().fit_transform(df2)["recency_weight"].iloc[0]
        assert r1 > r2

    def test_length_preserved(self):
        df = _make_df(8)
        result = InteractionFeatures().fit_transform(df)
        assert len(result) == 8

    def test_fit_returns_self(self):
        t = InteractionFeatures()
        assert t.fit(_make_df()) is t

    @pytest.mark.parametrize("days", [0, 10, 30, 90, 365])
    def test_recency_weight_various_days(self, days):
        df = _make_df(1)
        df["days_since_last_purchase"] = days
        result = InteractionFeatures().fit_transform(df)
        w = result["recency_weight"].iloc[0]
        assert 0.0 < w <= 1.0
