"""Extended tests for cart-mind feature engineering transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.features import (
    DiscountEncoder,
    InteractionFeatures,
    LagRollingFeatures,
    RatioFeatures,
)


@pytest.fixture
def base_df():
    return pd.DataFrame(
        {
            "user_age": [30, 45, 25],
            "purchase_count": [10, 2, 50],
            "avg_order_value": [120.0, 60.0, 30.0],
            "days_since_last_purchase": [5, 60, 1],
            "days_since_registration": [365, 30, 730],
            "session_count_7d": [8, 1, 15],
            "cart_abandon_rate": [0.2, 0.5, 0.1],
            "item_price": [100.0, 25.0, 200.0],
            "item_avg_rating": [4.5, 3.0, 4.8],
            "item_review_count": [200, 10, 5000],
            "item_inventory_level": [50, 5, 100],
            "item_discount_pct": [10.0, 25.0, 60.0],
            "view_count": [20, 3, 100],
            "click_count": [5, 1, 40],
            "wishlist_flag": [1, 0, 0],
            "same_category_purchases": [3, 0, 10],
        }
    )


# ---------------------------------------------------------------------------
# RatioFeatures
# ---------------------------------------------------------------------------


def test_ratio_features_adds_columns(base_df):
    result = RatioFeatures().fit_transform(base_df)
    for col in (
        "price_per_rating",
        "value_score",
        "engagement_rate",
        "purchase_intensity",
        "spend_per_purchase",
    ):
        assert col in result.columns


def test_ratio_features_engagement_rate(base_df):
    result = RatioFeatures().fit_transform(base_df)
    # engagement_rate = click_count / (view_count + eps)
    expected = base_df["click_count"].iloc[0] / (base_df["view_count"].iloc[0] + 1e-6)
    assert result["engagement_rate"].iloc[0] == pytest.approx(expected, rel=1e-4)


def test_ratio_features_no_null(base_df):
    result = RatioFeatures().fit_transform(base_df)
    assert result[["price_per_rating", "value_score", "engagement_rate"]].isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# InteractionFeatures
# ---------------------------------------------------------------------------


def test_interaction_features_adds_columns(base_df):
    result = InteractionFeatures().fit_transform(base_df)
    for col in ("affinity_score", "recency_weight", "price_sensitivity"):
        assert col in result.columns


def test_interaction_features_recency_weight_decay(base_df):
    result = InteractionFeatures().fit_transform(base_df)
    # Row 0: 5 days ago → weight close to 1; Row 1: 60 days → smaller
    assert result["recency_weight"].iloc[0] > result["recency_weight"].iloc[1]


def test_interaction_features_recency_values(base_df):
    result = InteractionFeatures().fit_transform(base_df)
    expected = np.exp(-5.0 / 30.0)
    assert result["recency_weight"].iloc[0] == pytest.approx(expected, rel=1e-5)


def test_interaction_features_affinity_nonnegative(base_df):
    result = InteractionFeatures().fit_transform(base_df)
    assert (result["affinity_score"] >= 0).all()


# ---------------------------------------------------------------------------
# LagRollingFeatures
# ---------------------------------------------------------------------------


def test_lag_rolling_fit_transform(base_df):
    lrf = LagRollingFeatures()
    lrf.fit(base_df)
    result = lrf.transform(base_df)
    for col in ("session_norm", "order_value_norm", "purchase_velocity"):
        assert col in result.columns


def test_lag_rolling_session_norm(base_df):
    lrf = LagRollingFeatures().fit(base_df)
    result = lrf.transform(base_df)
    session_mean = base_df["session_count_7d"].mean()
    expected_norm = base_df["session_count_7d"].iloc[0] / (session_mean + 1e-6)
    assert result["session_norm"].iloc[0] == pytest.approx(expected_norm, rel=1e-4)


def test_lag_rolling_purchase_velocity_positive(base_df):
    result = LagRollingFeatures().fit_transform(base_df)
    assert (result["purchase_velocity"] > 0).all()


# ---------------------------------------------------------------------------
# DiscountEncoder
# ---------------------------------------------------------------------------


def test_discount_encoder_adds_columns(base_df):
    result = DiscountEncoder().fit_transform(base_df)
    assert "discount_bucket" in result.columns
    assert "inventory_pressure" in result.columns


def test_discount_encoder_inventory_pressure_low_stock(base_df):
    result = DiscountEncoder().fit_transform(base_df)
    # Row 1: inventory_level=5 (< 10) → pressure=1
    assert result["inventory_pressure"].iloc[1] == 1.0


def test_discount_encoder_inventory_pressure_high_stock(base_df):
    result = DiscountEncoder().fit_transform(base_df)
    # Row 2: inventory_level=100 (>= 10) → pressure=0
    assert result["inventory_pressure"].iloc[2] == 0.0
