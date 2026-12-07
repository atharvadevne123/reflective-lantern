"""Second extended batch of tests for cart-mind validation helpers."""

from __future__ import annotations

import pytest

from app.validation import (
    ValidationIssue,
    cart_value_tier,
    check_catalog_coherence,
    check_engagement_coherence,
    check_price_coherence,
    check_quantity_coherence,
    check_temporal_coherence,
    cross_field_penalty_score,
    item_count_flag,
    normalise_payload,
    price_discount_pct,
    revenue_impact_score,
    sanitise_payload,
    validation_summary,
)


class TestValidationIssue:
    def test_message_attribute(self):
        exc = ValidationIssue("bad data", field="claimed_amount")
        assert exc.message == "bad data"

    def test_field_attribute(self):
        exc = ValidationIssue("missing", field="policy_type")
        assert exc.field == "policy_type"

    def test_field_defaults_to_none(self):
        exc = ValidationIssue("error")
        assert exc.field is None

    def test_is_exception(self):
        exc = ValidationIssue("test")
        assert isinstance(exc, Exception)

    def test_message_in_str(self):
        exc = ValidationIssue("readable message")
        assert "readable message" in str(exc)


class TestTemporalCoherenceExtended:
    def test_purchase_before_registration(self):
        warnings = check_temporal_coherence(
            {
                "days_since_registration": 10,
                "days_since_last_purchase": 20,
            }
        )
        assert len(warnings) == 1

    def test_equal_days_no_warning(self):
        warnings = check_temporal_coherence(
            {
                "days_since_registration": 30,
                "days_since_last_purchase": 30,
            }
        )
        assert len(warnings) == 0

    def test_missing_registration_no_warning(self):
        warnings = check_temporal_coherence({"days_since_last_purchase": 50})
        assert len(warnings) == 0

    def test_old_purchase_with_positive_count(self):
        warnings = check_temporal_coherence(
            {
                "purchase_count": 5,
                "days_since_last_purchase": 4000,
            }
        )
        assert len(warnings) >= 1

    def test_no_purchase_with_old_date_no_warning(self):
        warnings = check_temporal_coherence(
            {
                "purchase_count": 0,
                "days_since_last_purchase": 4000,
            }
        )
        assert len(warnings) == 0


class TestEngagementCoherenceExtended:
    def test_clicks_exceed_views(self):
        warnings = check_engagement_coherence({"view_count": 5, "click_count": 10})
        assert len(warnings) == 1

    def test_equal_clicks_views(self):
        warnings = check_engagement_coherence({"view_count": 5, "click_count": 5})
        assert len(warnings) == 0

    def test_clicks_less_than_views(self):
        warnings = check_engagement_coherence({"view_count": 100, "click_count": 10})
        assert len(warnings) == 0

    def test_missing_view_count(self):
        warnings = check_engagement_coherence({"click_count": 5})
        assert len(warnings) == 0


class TestCatalogCoherenceExtended:
    def test_rating_without_reviews(self):
        warnings = check_catalog_coherence({"item_avg_rating": 4.5, "item_review_count": 0})
        assert len(warnings) == 1

    def test_rating_zero_no_warning(self):
        warnings = check_catalog_coherence({"item_avg_rating": 0.0, "item_review_count": 0})
        assert len(warnings) == 0

    def test_rating_with_reviews_valid(self):
        warnings = check_catalog_coherence({"item_avg_rating": 4.5, "item_review_count": 100})
        assert len(warnings) == 0


class TestPriceCoherenceExtended:
    def test_negative_discount_warning(self):
        warnings = check_price_coherence({"item_discount_pct": -5.0})
        assert len(warnings) >= 1

    def test_discount_over_100_warning(self):
        warnings = check_price_coherence({"item_discount_pct": 110.0})
        assert len(warnings) >= 1

    def test_valid_discount_no_warning(self):
        warnings = check_price_coherence({"item_discount_pct": 20.0})
        assert len(warnings) == 0

    def test_negative_price_warning(self):
        warnings = check_price_coherence({"item_price": -10.0})
        assert len(warnings) >= 1

    def test_negative_avg_order_warning(self):
        warnings = check_price_coherence({"avg_order_value": -50.0})
        assert len(warnings) >= 1


class TestQuantityCoherenceExtended:
    def test_zero_cart_items_positive_value(self):
        warnings = check_quantity_coherence({"cart_item_count": 0, "cart_value": 50.0})
        assert len(warnings) >= 1

    def test_nonzero_items_positive_value_valid(self):
        warnings = check_quantity_coherence({"cart_item_count": 3, "cart_value": 50.0})
        assert len(warnings) == 0

    def test_zero_purchases_positive_avg_order(self):
        warnings = check_quantity_coherence({"purchase_count": 0, "avg_order_value": 25.0})
        assert len(warnings) >= 1


class TestRevenueImpactScore:
    def test_zero_probability_zero_revenue(self):
        assert revenue_impact_score(100.0, 0.0) == 0.0

    def test_full_probability_no_discount(self):
        assert revenue_impact_score(100.0, 1.0) == 100.0

    def test_negative_cart_value_zero(self):
        assert revenue_impact_score(-100.0, 0.5) == 0.0

    def test_fifty_percent_discount(self):
        result = revenue_impact_score(100.0, 1.0, discount_pct=50.0)
        assert result == 50.0

    def test_one_hundred_percent_discount(self):
        assert revenue_impact_score(100.0, 1.0, discount_pct=100.0) == 0.0

    @pytest.mark.parametrize("prob", [-0.1, 1.1, 2.0])
    def test_out_of_range_probability_zero(self, prob):
        assert revenue_impact_score(100.0, prob) == 0.0


class TestCartValueTier:
    @pytest.mark.parametrize(
        "value,tier",
        [
            (0.0, "low"),
            (24.99, "low"),
            (25.0, "medium"),
            (99.99, "medium"),
            (100.0, "high"),
            (499.99, "high"),
            (500.0, "premium"),
            (10000.0, "premium"),
        ],
    )
    def test_tier_boundaries(self, value, tier):
        assert cart_value_tier(value) == tier


class TestPriceDiscountPct:
    def test_full_discount(self):
        assert price_discount_pct(100.0, 0.0) == 100.0

    def test_no_discount(self):
        assert price_discount_pct(100.0, 100.0) == 0.0

    def test_fifty_percent(self):
        assert price_discount_pct(100.0, 50.0) == 50.0

    def test_zero_original_price(self):
        assert price_discount_pct(0.0, 50.0) == 0.0

    def test_discounted_above_original_clamped(self):
        result = price_discount_pct(100.0, 150.0)
        assert result == 0.0


class TestItemCountFlag:
    def test_below_threshold(self):
        assert item_count_flag(5) is False

    def test_at_threshold(self):
        assert item_count_flag(10) is True

    def test_above_threshold(self):
        assert item_count_flag(100) is True

    def test_custom_threshold(self):
        assert item_count_flag(5, bulk_threshold=5) is True


class TestCrossFieldPenaltyScore:
    def test_no_warnings_zero_penalty(self):
        assert cross_field_penalty_score([]) == 0.0

    def test_one_warning_penalty(self):
        assert cross_field_penalty_score(["w1"]) == pytest.approx(0.1)

    def test_ten_warnings_capped_at_one(self):
        assert cross_field_penalty_score(["w"] * 10) == 1.0

    def test_twenty_warnings_capped(self):
        assert cross_field_penalty_score(["w"] * 20) == 1.0


class TestNormalisePayload:
    def test_fills_missing_keys(self):
        result = normalise_payload({"a": 1}, defaults={"a": 0, "b": 2})
        assert result["a"] == 1
        assert result["b"] == 2

    def test_no_defaults_returns_copy(self):
        payload = {"x": 1, "y": 2}
        result = normalise_payload(payload)
        assert result == payload
        assert result is not payload

    def test_payload_overrides_defaults(self):
        result = normalise_payload({"key": "custom"}, defaults={"key": "default"})
        assert result["key"] == "custom"


class TestSanitisePayload:
    def test_clamps_negative_discount(self):
        result = sanitise_payload({"item_discount_pct": -10.0})
        assert result["item_discount_pct"] == 0.0

    def test_clamps_discount_above_100(self):
        result = sanitise_payload({"item_discount_pct": 150.0})
        assert result["item_discount_pct"] == 100.0

    def test_clamps_negative_price(self):
        result = sanitise_payload({"item_price": -5.0})
        assert result["item_price"] == 0.0

    def test_valid_values_unchanged(self):
        result = sanitise_payload({"item_discount_pct": 20.0, "item_price": 50.0})
        assert result["item_discount_pct"] == 20.0
        assert result["item_price"] == 50.0


class TestValidationSummary:
    def test_no_warnings_empty_summary(self):
        result = validation_summary({})
        assert result["total_warnings"] == 0
        assert result["most_common_warning"] is None

    def test_summary_counts_warnings(self):
        result = validation_summary({"0": ["w1", "w2"], "1": ["w1"]})
        assert result["total_warnings"] == 3
        assert result["affected_payloads"] == 2

    def test_most_common_warning(self):
        result = validation_summary({"0": ["w1", "w1", "w2"]})
        assert result["most_common_warning"] == "w1"
