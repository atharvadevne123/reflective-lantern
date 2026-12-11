"""Extended tests for cart-mind app/validation.py (batch 4)."""

from __future__ import annotations

import pytest

from app.validation import (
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
    session_quality_score,
    validate_batch,
    validate_payload,
    validation_summary,
)


class TestCheckTemporalCoherence:
    def test_coherent_payload_no_warnings(self) -> None:
        payload = {"days_since_registration": 100, "days_since_last_purchase": 50}
        assert check_temporal_coherence(payload) == []

    def test_purchase_before_signup_warning(self) -> None:
        payload = {"days_since_registration": 10, "days_since_last_purchase": 50}
        assert len(check_temporal_coherence(payload)) == 1

    def test_missing_fields_no_warning(self) -> None:
        assert check_temporal_coherence({}) == []

    def test_old_purchase_with_positive_count_warning(self) -> None:
        payload = {
            "days_since_registration": 5000,
            "days_since_last_purchase": 4000,
            "purchase_count": 5,
        }
        assert len(check_temporal_coherence(payload)) == 1


class TestCheckEngagementCoherence:
    def test_coherent_no_warnings(self) -> None:
        payload = {"view_count": 10, "click_count": 5}
        assert check_engagement_coherence(payload) == []

    def test_clicks_exceed_views_warning(self) -> None:
        payload = {"view_count": 3, "click_count": 10}
        assert len(check_engagement_coherence(payload)) == 1

    def test_no_fields_no_warning(self) -> None:
        assert check_engagement_coherence({}) == []


class TestCheckCatalogCoherence:
    def test_coherent_no_warnings(self) -> None:
        payload = {"item_avg_rating": 4.5, "item_review_count": 10}
        assert check_catalog_coherence(payload) == []

    def test_rating_with_zero_reviews_warning(self) -> None:
        payload = {"item_avg_rating": 4.5, "item_review_count": 0}
        assert len(check_catalog_coherence(payload)) == 1

    def test_zero_rating_zero_reviews_no_warning(self) -> None:
        payload = {"item_avg_rating": 0.0, "item_review_count": 0}
        assert check_catalog_coherence(payload) == []


class TestCheckPriceCoherence:
    def test_valid_prices_no_warnings(self) -> None:
        payload = {"item_price": 50.0, "item_discount_pct": 10.0}
        assert check_price_coherence(payload) == []

    def test_negative_discount_warning(self) -> None:
        payload = {"item_discount_pct": -5.0}
        assert len(check_price_coherence(payload)) == 1

    def test_discount_over_100_warning(self) -> None:
        payload = {"item_discount_pct": 110.0}
        assert len(check_price_coherence(payload)) == 1

    def test_negative_price_warning(self) -> None:
        payload = {"item_price": -10.0}
        assert len(check_price_coherence(payload)) == 1


class TestRevenueImpactScore:
    def test_zero_probability(self) -> None:
        assert revenue_impact_score(100.0, 0.0) == 0.0

    def test_full_probability_no_discount(self) -> None:
        result = revenue_impact_score(100.0, 1.0)
        assert result == pytest.approx(100.0)

    def test_half_discount(self) -> None:
        result = revenue_impact_score(100.0, 1.0, discount_pct=50.0)
        assert result == pytest.approx(50.0)

    def test_negative_cart_value(self) -> None:
        assert revenue_impact_score(-50.0, 0.5) == 0.0

    def test_probability_above_one(self) -> None:
        assert revenue_impact_score(100.0, 1.5) == 0.0


class TestCartValueTier:
    @pytest.mark.parametrize(
        "value,tier",
        [
            (0.0, "low"),
            (24.9, "low"),
            (25.0, "medium"),
            (99.9, "medium"),
            (100.0, "high"),
            (499.9, "high"),
            (500.0, "premium"),
        ],
    )
    def test_tiers(self, value: float, tier: str) -> None:
        assert cart_value_tier(value) == tier


class TestItemCountFlag:
    def test_below_threshold_false(self) -> None:
        assert item_count_flag(5, bulk_threshold=10) is False

    def test_at_threshold_true(self) -> None:
        assert item_count_flag(10, bulk_threshold=10) is True

    def test_above_threshold_true(self) -> None:
        assert item_count_flag(15, bulk_threshold=10) is True


class TestPriceDiscountPct:
    def test_no_discount(self) -> None:
        assert price_discount_pct(100.0, 100.0) == pytest.approx(0.0)

    def test_half_discount(self) -> None:
        assert price_discount_pct(100.0, 50.0) == pytest.approx(50.0)

    def test_zero_original(self) -> None:
        assert price_discount_pct(0.0, 50.0) == pytest.approx(0.0)

    def test_discounted_above_original_floored(self) -> None:
        result = price_discount_pct(100.0, 150.0)
        assert result == pytest.approx(0.0)


class TestSessionQualityScore:
    def test_empty_payload_zero(self) -> None:
        assert session_quality_score({}) == pytest.approx(0.0)

    def test_all_signals_full_score(self) -> None:
        payload = {
            "view_count": 5,
            "click_count": 3,
            "cart_item_count": 2,
            "purchase_count": 1,
            "avg_order_value": 50.0,
        }
        assert session_quality_score(payload) == pytest.approx(1.0)

    def test_partial_signals_partial_score(self) -> None:
        payload = {"view_count": 5, "click_count": 3}
        score = session_quality_score(payload)
        assert 0.0 < score < 1.0


class TestCrossFieldPenaltyScore:
    def test_no_warnings_zero_penalty(self) -> None:
        assert cross_field_penalty_score([]) == pytest.approx(0.0)

    def test_one_warning(self) -> None:
        assert cross_field_penalty_score(["w1"]) == pytest.approx(0.1)

    def test_ten_warnings_capped_at_one(self) -> None:
        warnings = ["w"] * 10
        assert cross_field_penalty_score(warnings) == pytest.approx(1.0)


class TestNormalisePayload:
    def test_fills_missing_from_defaults(self) -> None:
        result = normalise_payload({"a": 1}, defaults={"a": 0, "b": 2})
        assert result["b"] == 2
        assert result["a"] == 1

    def test_no_defaults_returns_copy(self) -> None:
        payload = {"x": 10}
        result = normalise_payload(payload)
        assert result == payload
        assert result is not payload


class TestValidateBatch:
    def test_clean_payloads_empty_result(self) -> None:
        payloads = [{"view_count": 5, "click_count": 2}]
        result = validate_batch(payloads)
        assert result == {}

    def test_problematic_payload_captured(self) -> None:
        payloads = [{"view_count": 2, "click_count": 10}]
        result = validate_batch(payloads)
        assert "0" in result


class TestValidationSummary:
    def test_empty_results(self) -> None:
        summary = validation_summary({})
        assert summary["total_warnings"] == 0
        assert summary["most_common_warning"] is None

    def test_non_empty_results(self) -> None:
        results = {"0": ["warning A", "warning A"], "1": ["warning B"]}
        summary = validation_summary(results)
        assert summary["total_warnings"] == 3
        assert summary["most_common_warning"] == "warning A"
