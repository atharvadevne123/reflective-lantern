"""Extended tests for feature engineering helpers in features.py."""

from __future__ import annotations

import pytest

from app.features import (
    avg_word_length,
    capitalisation_ratio,
    char_ngram_density,
    count_emojis,
    count_hashtags,
    count_mentions,
    encode_cyclical,
    exclamation_density,
    follower_bucket,
    has_url,
    hashtag_diversity_score,
    question_density,
    sentiment_score,
    text_complexity_score,
    unique_word_ratio,
    word_count,
)


def test_count_emojis_with_emojis() -> None:
    assert count_emojis("Hello 🚀 World 🎉") == 2


def test_count_emojis_no_emojis() -> None:
    assert count_emojis("plain text") == 0


def test_count_hashtags() -> None:
    assert count_hashtags("#hello #world") == 2


def test_count_hashtags_none() -> None:
    assert count_hashtags("no tags here") == 0


def test_count_mentions() -> None:
    assert count_mentions("@alice @bob replied") == 2


def test_has_url_true() -> None:
    assert has_url("check https://example.com")


def test_has_url_false() -> None:
    assert not has_url("no link here")


def test_exclamation_density_positive() -> None:
    text = "Wow! Great! Amazing!"
    assert exclamation_density(text) > 0.0


def test_exclamation_density_zero() -> None:
    assert exclamation_density("calm text") == 0.0


def test_question_density_positive() -> None:
    assert question_density("What? Why? How?") > 0.0


def test_capitalisation_ratio() -> None:
    ratio = capitalisation_ratio("Hello World LOUD")
    assert 0.0 <= ratio <= 1.0


def test_avg_word_length_normal() -> None:
    result = avg_word_length("hello world")
    assert result == pytest.approx(5.0)


def test_avg_word_length_empty() -> None:
    assert avg_word_length("") == 0.0


def test_encode_cyclical_range() -> None:
    sin_val, cos_val = encode_cyclical(6, 24)
    assert -1.0 <= sin_val <= 1.0
    assert -1.0 <= cos_val <= 1.0


def test_follower_bucket_zero() -> None:
    assert follower_bucket(0) == 0


def test_follower_bucket_large() -> None:
    assert follower_bucket(10_000_000) > 0


def test_sentiment_score_range() -> None:
    score = sentiment_score("I love this amazing product!")
    assert -1.0 <= score <= 1.0


def test_hashtag_diversity_score_multiple() -> None:
    score = hashtag_diversity_score("#python #ai #ml #data #science")
    assert score > 0.0


def test_char_ngram_density_positive() -> None:
    density = char_ngram_density("hello world", n=3)
    assert density > 0.0


def test_word_count_non_empty() -> None:
    assert word_count("one two three") == 3


def test_unique_word_ratio_all_unique() -> None:
    assert unique_word_ratio("the quick brown fox") == pytest.approx(1.0)


def test_unique_word_ratio_all_same() -> None:
    ratio = unique_word_ratio("word word word word")
    assert ratio == pytest.approx(0.25)


def test_text_complexity_score_in_range() -> None:
    score = text_complexity_score("The quick brown fox jumps over the lazy dog")
    assert 0.0 <= score <= 1.0


def test_text_complexity_score_empty_text() -> None:
    score = text_complexity_score("")
    assert 0.0 <= score <= 1.0
