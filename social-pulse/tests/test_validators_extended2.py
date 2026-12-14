"""Extended tests for input validation helpers in validators.py."""

from __future__ import annotations

import pytest

from app.validators import (
    check_repetitive_content,
    estimate_reading_time_seconds,
    is_alpha_text,
    is_suspicious_text,
    sanitise_text,
    validate_hashtag_consistency,
    validate_mention_consistency,
    validate_sample,
    validate_url,
    word_count,
)


def test_sanitise_text_basic() -> None:
    assert sanitise_text("  Hello World  ") == "Hello World"


def test_sanitise_text_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty after sanitisation"):
        sanitise_text("   ")


def test_validate_hashtag_consistency_counts_hashes() -> None:
    assert validate_hashtag_consistency("Hello #world #python", 0) == 2


def test_validate_hashtag_consistency_no_hashtags() -> None:
    assert validate_hashtag_consistency("No hashtags here", 5) == 0


def test_validate_mention_consistency_counts_mentions() -> None:
    assert validate_mention_consistency("@alice and @bob", 0) == 2


def test_check_repetitive_content_detected() -> None:
    assert check_repetitive_content("a" * 35) is True


def test_check_repetitive_content_not_detected() -> None:
    assert check_repetitive_content("hello world normal text") is False


def test_check_repetitive_content_at_threshold() -> None:
    assert check_repetitive_content("a" * 30, threshold=30) is True


def test_validate_url_with_url() -> None:
    assert validate_url("check https://example.com out") is True


def test_validate_url_no_url() -> None:
    assert validate_url("no link here") is False


def test_validate_url_http() -> None:
    assert validate_url("visit http://example.com now") is True


def test_estimate_reading_time_minimum_one_second() -> None:
    assert estimate_reading_time_seconds("a") >= 1.0


def test_estimate_reading_time_longer_text() -> None:
    text = "word " * 238
    secs = estimate_reading_time_seconds(text, wpm=238)
    assert secs == pytest.approx(60.0, rel=0.1)


def test_is_alpha_text_true() -> None:
    assert is_alpha_text("hello 123") is True


def test_is_alpha_text_false() -> None:
    assert is_alpha_text("12345 !@#") is False


def test_word_count_normal() -> None:
    assert word_count("one two three") == 3


def test_word_count_empty() -> None:
    assert word_count("") == 0


def test_is_suspicious_text_no_alpha() -> None:
    assert is_suspicious_text("12345 !@#$%") is True


def test_is_suspicious_text_repetitive() -> None:
    assert is_suspicious_text("a" * 50) is True


def test_is_suspicious_text_normal() -> None:
    assert is_suspicious_text("Just a normal post here!") is False


def test_validate_sample_full() -> None:
    sample = {
        "text": "  Hello #world  ",
        "author_followers": 500,
        "hashtag_count": 0,
        "mention_count": 0,
        "hour_of_day": 10,
        "day_of_week": 2,
    }
    result = validate_sample(sample)
    assert result["text"] == "Hello #world"
    assert result["hashtag_count"] == 1


def test_validate_sample_clamps_hour() -> None:
    sample = {"text": "hi", "author_followers": 0, "hour_of_day": 99, "day_of_week": 0}
    result = validate_sample(sample)
    assert result["hour_of_day"] == 23
