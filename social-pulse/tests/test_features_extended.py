"""Extended tests for social-pulse features module."""

from __future__ import annotations

import pytest


def test_count_emojis_multiple():
    """count_emojis counts multiple emoji sequences."""
    from app.features import count_emojis

    assert count_emojis("hello 🎉 world 🚀") == 2
    assert count_emojis("no emoji here") == 0


def test_count_hashtags_mixed():
    """count_hashtags counts only #hashtag tokens."""
    from app.features import count_hashtags

    assert count_hashtags("#hello #world foo") == 2
    assert count_hashtags("no tags") == 0
    assert count_hashtags("#a#b") == 2


def test_count_mentions():
    """count_mentions counts @mention tokens."""
    from app.features import count_mentions

    assert count_mentions("@alice and @bob are here") == 2
    assert count_mentions("no mentions") == 0


def test_has_url():
    """has_url detects HTTP and HTTPS URLs."""
    from app.features import has_url

    assert has_url("visit https://example.com today") == 1
    assert has_url("no url here") == 0
    assert has_url("check www.test.com out") == 1


def test_exclamation_density_empty():
    """exclamation_density returns 0.0 for empty string."""
    from app.features import exclamation_density

    assert exclamation_density("") == 0.0


def test_exclamation_density_value():
    """exclamation_density computes correct ratio."""
    from app.features import exclamation_density

    text = "!!"  # 2 out of 2 chars
    assert exclamation_density(text) == pytest.approx(1.0)


def test_question_density():
    """question_density computes correct ratio."""
    from app.features import question_density

    assert question_density("") == 0.0
    assert question_density("????") == pytest.approx(1.0)


def test_capitalisation_ratio():
    """capitalisation_ratio returns correct uppercase fraction."""
    from app.features import capitalisation_ratio

    assert capitalisation_ratio("HELLO") == pytest.approx(1.0)
    assert capitalisation_ratio("hello") == pytest.approx(0.0)
    assert capitalisation_ratio("HeLLo") == pytest.approx(0.6)
    assert capitalisation_ratio("123") == 0.0


def test_avg_word_length_basic():
    """avg_word_length computes mean word length."""
    from app.features import avg_word_length

    assert avg_word_length("ab cde") == pytest.approx(2.5)
    assert avg_word_length("") == 0.0


def test_encode_cyclical_zero():
    """encode_cyclical at 0 returns (0, 1)."""

    from app.features import encode_cyclical

    s, c = encode_cyclical(0, 24)
    assert s == pytest.approx(0.0)
    assert c == pytest.approx(1.0)


def test_encode_cyclical_quarter():
    """encode_cyclical at period/4 returns (1, ~0)."""

    from app.features import encode_cyclical

    s, c = encode_cyclical(6, 24)  # 6/24 = quarter period
    assert s == pytest.approx(1.0, abs=1e-6)
    assert c == pytest.approx(0.0, abs=1e-6)


def test_follower_bucket_boundaries():
    """follower_bucket maps counts to correct buckets."""
    from app.features import follower_bucket

    assert follower_bucket(0) == 0
    assert follower_bucket(99) == 0
    assert follower_bucket(100) == 1
    assert follower_bucket(999) == 1
    assert follower_bucket(1_000) == 2
    assert follower_bucket(10_000) == 3
    assert follower_bucket(100_000) == 4
    assert follower_bucket(1_000_000) == 5
    assert follower_bucket(10_000_000) == 6


def test_text_stat_transformer_shape():
    """TextStatTransformer produces the expected array shape."""
    from app.features import TextStatTransformer

    t = TextStatTransformer()
    samples = [
        {
            "text": "Hello #world",
            "hour_of_day": 10,
            "day_of_week": 3,
            "author_followers": 500,
            "has_media": True,
            "has_link": False,
        },
        {
            "text": "Another post",
            "hour_of_day": 20,
            "day_of_week": 1,
            "author_followers": 100,
            "has_media": False,
            "has_link": True,
        },
    ]
    out = t.fit_transform(samples)
    assert out.shape == (2, len(TextStatTransformer.FEATURE_NAMES))


def test_text_stat_transformer_feature_names():
    """TextStatTransformer.get_feature_names_out returns correct names."""
    from app.features import TextStatTransformer

    t = TextStatTransformer()
    names = t.get_feature_names_out()
    assert "hashtag_count" in names
    assert "follower_bucket" in names
    assert len(names) == 17


def test_char_ngram_density_unique():
    """char_ngram_density of unique 3-grams equals 1.0."""
    from app.features import char_ngram_density

    text = "abcde"  # ngrams: abc, bcd, cde — all unique
    score = char_ngram_density(text, n=3)
    assert score == pytest.approx(1.0)


def test_char_ngram_density_short():
    """char_ngram_density returns 0.0 when text shorter than n."""
    from app.features import char_ngram_density

    assert char_ngram_density("ab", n=3) == 0.0


def test_sentiment_score_positive():
    """sentiment_score returns positive value for positive words."""
    from app.features import sentiment_score

    assert sentiment_score("great amazing win") > 0.0


def test_sentiment_score_negative():
    """sentiment_score returns negative value for negative words."""
    from app.features import sentiment_score

    assert sentiment_score("hate terrible fail") < 0.0


def test_sentiment_score_neutral():
    """sentiment_score returns 0.0 for neutral text."""
    from app.features import sentiment_score

    assert sentiment_score("the cat sat on the mat") == 0.0


def test_hashtag_diversity_score_all_unique():
    """hashtag_diversity_score returns 1.0 for all unique tags."""
    from app.features import hashtag_diversity_score

    assert hashtag_diversity_score("#foo #bar #baz") == pytest.approx(1.0)


def test_hashtag_diversity_score_duplicates():
    """hashtag_diversity_score returns <1.0 for repeated tags."""
    from app.features import hashtag_diversity_score

    score = hashtag_diversity_score("#foo #foo #bar")
    assert score == pytest.approx(2 / 3)


def test_hashtag_diversity_score_no_tags():
    """hashtag_diversity_score returns 0.0 when there are no hashtags."""
    from app.features import hashtag_diversity_score

    assert hashtag_diversity_score("no tags here") == 0.0
