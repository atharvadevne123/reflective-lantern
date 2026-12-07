"""Tests for session_quality_score() in cart-mind validation module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.validation import session_quality_score


class TestSessionQualityScore:
    def test_empty_payload_zero(self) -> None:
        assert session_quality_score({}) == 0.0

    def test_all_signals_present_returns_one(self) -> None:
        payload = {
            "view_count": 5,
            "click_count": 2,
            "cart_item_count": 3,
            "purchase_count": 1,
            "avg_order_value": 50.0,
        }
        assert session_quality_score(payload) == 1.0

    def test_partial_signals(self) -> None:
        payload = {"view_count": 1, "click_count": 1}
        assert session_quality_score(payload) == 0.4

    def test_zero_values_not_counted(self) -> None:
        payload = {"view_count": 0, "click_count": 0, "cart_item_count": 1}
        assert session_quality_score(payload) == 0.2

    def test_score_bounded_zero_one(self) -> None:
        # Ensure score is always in [0, 1] regardless of input
        payload = {
            "view_count": 100,
            "click_count": 50,
            "cart_item_count": 10,
            "purchase_count": 5,
            "avg_order_value": 500.0,
        }
        result = session_quality_score(payload)
        assert 0.0 <= result <= 1.0
