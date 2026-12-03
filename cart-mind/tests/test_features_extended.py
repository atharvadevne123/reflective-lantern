"""Extended tests for cart-mind app/features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import InteractionFeatures, RatioFeatures


def _base_df(**overrides) -> pd.DataFrame:
    base = {
        "user_age": [30.0],
        "purchase_count": [5.0],
        "avg_order_value": [100.0],
        "days_since_last_purchase": [10.0],
        "days_since_registration": [365.0],
        "session_count_7d": [3.0],
        "cart_abandon_rate": [0.2],
        "item_price": [80.0],
        "item_avg_rating": [4.0],
        "item_review_count": [50.0],
        "item_inventory_level": [100.0],
        "item_discount_pct": [0.1],
        "view_count": [10.0],
        "click_count": [5.0],
        "wishlist_flag": [1.0],
        "same_category_purchases": [2.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestRatioFeaturesExtended:
    def test_adds_price_per_rating(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert "price_per_rating" in result.columns

    def test_adds_value_score(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert "value_score" in result.columns

    def test_adds_engagement_rate(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert "engagement_rate" in result.columns

    def test_adds_purchase_intensity(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert "purchase_intensity" in result.columns

    def test_adds_spend_per_purchase(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert "spend_per_purchase" in result.columns

    def test_does_not_modify_original(self) -> None:
        df = _base_df()
        RatioFeatures().transform(df)
        assert "price_per_rating" not in df.columns

    def test_zero_views_engagement_rate_non_nan(self) -> None:
        df = _base_df(view_count=[0.0])
        result = RatioFeatures().transform(df)
        assert not pd.isna(result["engagement_rate"].iloc[0])

    def test_engagement_rate_between_zero_and_one_typical(self) -> None:
        df = _base_df(click_count=[3.0], view_count=[10.0])
        result = RatioFeatures().transform(df)
        assert 0.0 <= result["engagement_rate"].iloc[0] <= 1.0

    def test_fit_returns_self(self) -> None:
        t = RatioFeatures()
        assert t.fit(_base_df()) is t

    def test_value_score_non_negative(self) -> None:
        result = RatioFeatures().transform(_base_df())
        assert result["value_score"].iloc[0] >= 0.0


class TestInteractionFeaturesExtended:
    def test_adds_affinity_score(self) -> None:
        result = InteractionFeatures().transform(_base_df())
        assert "affinity_score" in result.columns

    def test_adds_recency_weight(self) -> None:
        result = InteractionFeatures().transform(_base_df())
        assert "recency_weight" in result.columns

    def test_adds_price_sensitivity(self) -> None:
        result = InteractionFeatures().transform(_base_df())
        assert "price_sensitivity" in result.columns

    def test_does_not_modify_original(self) -> None:
        df = _base_df()
        InteractionFeatures().transform(df)
        assert "affinity_score" not in df.columns

    def test_recency_weight_between_zero_and_one(self) -> None:
        result = InteractionFeatures().transform(_base_df())
        assert 0.0 < result["recency_weight"].iloc[0] <= 1.0

    def test_recent_purchase_higher_recency_weight(self) -> None:
        df1 = _base_df(days_since_last_purchase=[1.0])
        df2 = _base_df(days_since_last_purchase=[100.0])
        r1 = InteractionFeatures().transform(df1)["recency_weight"].iloc[0]
        r2 = InteractionFeatures().transform(df2)["recency_weight"].iloc[0]
        assert r1 > r2

    def test_zero_avg_order_value_no_nan_price_sensitivity(self) -> None:
        df = _base_df(avg_order_value=[0.0])
        result = InteractionFeatures().transform(df)
        assert not pd.isna(result["price_sensitivity"].iloc[0])

    def test_fit_returns_self(self) -> None:
        t = InteractionFeatures()
        assert t.fit(_base_df()) is t

    def test_affinity_score_non_negative(self) -> None:
        result = InteractionFeatures().transform(_base_df())
        assert result["affinity_score"].iloc[0] >= 0.0
