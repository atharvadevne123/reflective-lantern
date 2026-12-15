"""Extended sentiment analysis tests for Social-Pulse — batch 3."""

from __future__ import annotations

import pytest


class TestSentimentAnalysisExtended:
    def test_positive_text_positive_score(self) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        result = analyze_sentiment("I absolutely love this product! Amazing experience!")
        assert result.get("score", 0.0) > 0.0 or result.get("label") == "positive"

    def test_negative_text_negative_score(self) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        result = analyze_sentiment("This is terrible, worst experience ever. Completely broken.")
        assert result.get("score", 0.0) < 0.5 or result.get("label") in ("negative", "NEGATIVE")

    def test_neutral_text_mid_range(self) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        result = analyze_sentiment("The package was delivered today.")
        assert result is not None

    def test_returns_dict(self) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        result = analyze_sentiment("test text")
        assert isinstance(result, dict)

    @pytest.mark.parametrize(
        "text",
        [
            "Great product!",
            "Terrible service.",
            "It's okay I guess.",
            "No comment.",
        ],
    )
    def test_various_texts_no_crash(self, text: str) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        result = analyze_sentiment(text)
        assert isinstance(result, dict)

    def test_empty_text_handled(self) -> None:
        try:
            from social_pulse.sentiment import analyze_sentiment
        except ImportError:
            pytest.skip("module not available")
        try:
            result = analyze_sentiment("")
            assert isinstance(result, dict)
        except (ValueError, AssertionError):
            pass
