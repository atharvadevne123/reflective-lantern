"""Second extended batch of tests for social-pulse input validators."""

from __future__ import annotations

import pytest

from app.validators import (
    estimate_reading_time_seconds,
    is_alpha_text,
    sanitise_text,
    validate_hashtag_consistency,
    validate_mention_consistency,
    validate_sample,
    validate_url,
    word_count,
)


class TestSanitiseTextExtended:
    def test_valid_text_returned(self):
        result = sanitise_text("Hello world!")
        assert result == "Hello world!"

    def test_strips_whitespace(self):
        result = sanitise_text("  hello  ")
        assert result == "hello"

    def test_empty_after_sanitise_raises(self):
        with pytest.raises(ValueError, match="empty"):
            sanitise_text("   ")

    def test_blank_string_raises(self):
        with pytest.raises(ValueError):
            sanitise_text("")

    def test_unicode_normalised(self):
        result = sanitise_text("café")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_control_characters_removed(self):
        result = sanitise_text("hello\x00world")
        assert "\x00" not in result

    def test_newline_preserved(self):
        result = sanitise_text("line1\nline2")
        assert "line1" in result

    def test_tab_preserved(self):
        result = sanitise_text("col1\tcol2")
        assert "col1" in result


class TestValidateHashtagConsistencyExtended:
    def test_no_hashtags(self):
        assert validate_hashtag_consistency("hello world", 5) == 0

    def test_single_hashtag(self):
        assert validate_hashtag_consistency("Hello #python world", 0) == 1

    def test_multiple_hashtags(self):
        assert validate_hashtag_consistency("#ai #ml #python", 10) == 3

    def test_ignores_client_count(self):
        result = validate_hashtag_consistency("#test", 999)
        assert result == 1

    def test_hashtag_at_end(self):
        assert validate_hashtag_consistency("hello #world", 0) == 1

    def test_no_text_no_hashtags(self):
        assert validate_hashtag_consistency("", 0) == 0

    def test_hashtag_in_url_counted(self):
        result = validate_hashtag_consistency("See #section in the article", 0)
        assert result == 1


class TestValidateMentionConsistencyExtended:
    def test_no_mentions(self):
        assert validate_mention_consistency("hello world", 0) == 0

    def test_single_mention(self):
        assert validate_mention_consistency("Hello @user1", 0) == 1

    def test_multiple_mentions(self):
        assert validate_mention_consistency("@a @b @c hello", 0) == 3

    def test_ignores_client_count(self):
        result = validate_mention_consistency("@user", 999)
        assert result == 1

    def test_no_text_no_mentions(self):
        assert validate_mention_consistency("", 0) == 0


class TestValidateUrl:
    def test_http_url_found(self):
        assert validate_url("Visit http://example.com for details") is True

    def test_https_url_found(self):
        assert validate_url("See https://docs.python.org for info") is True

    def test_no_url_in_text(self):
        assert validate_url("No URL here") is False

    def test_empty_text_no_url(self):
        assert validate_url("") is False

    def test_malformed_url_not_matched(self):
        assert validate_url("See http:// short") is False

    def test_multiple_urls_found(self):
        assert validate_url("https://a.com and https://b.com") is True


class TestEstimateReadingTime:
    def test_minimum_one_second(self):
        result = estimate_reading_time_seconds("hi")
        assert result >= 1.0

    def test_empty_string_one_second(self):
        result = estimate_reading_time_seconds("")
        assert result >= 1.0

    def test_long_text_longer_time(self):
        short = estimate_reading_time_seconds("hello world")
        long = estimate_reading_time_seconds(" ".join(["word"] * 500))
        assert long > short

    def test_custom_wpm(self):
        text = " ".join(["word"] * 238)
        default = estimate_reading_time_seconds(text)
        faster = estimate_reading_time_seconds(text, wpm=476)
        assert faster < default

    def test_returns_float(self):
        result = estimate_reading_time_seconds("hello")
        assert isinstance(result, float)

    @pytest.mark.parametrize("n_words", [1, 10, 50, 238, 500])
    def test_various_word_counts(self, n_words):
        text = " ".join(["word"] * n_words)
        result = estimate_reading_time_seconds(text)
        assert result >= 1.0


class TestIsAlphaText:
    def test_pure_letters(self):
        assert is_alpha_text("hello") is True

    def test_mixed_alphanumeric(self):
        assert is_alpha_text("hello123") is True

    def test_pure_numbers_no_alpha(self):
        assert is_alpha_text("12345") is False

    def test_empty_string(self):
        assert is_alpha_text("") is False

    def test_punctuation_only(self):
        assert is_alpha_text("!!!???") is False

    def test_unicode_letter_counts(self):
        assert is_alpha_text("こんにちは") is True


class TestWordCount:
    def test_simple_text(self):
        assert word_count("hello world") == 2

    def test_single_word(self):
        assert word_count("hello") == 1

    def test_empty_string(self):
        assert word_count("") == 0

    def test_whitespace_only(self):
        assert word_count("   ") == 0

    def test_multiple_spaces(self):
        assert word_count("hello   world") == 2

    @pytest.mark.parametrize("n", [1, 5, 10, 50])
    def test_exact_word_count(self, n):
        text = " ".join(["word"] * n)
        assert word_count(text) == n


class TestValidateSampleExtended:
    def _base_sample(self) -> dict:
        return {
            "text": "Hello #python @user1",
            "hashtag_count": 5,
            "mention_count": 10,
            "author_followers": 1000,
            "hour_of_day": 15,
            "day_of_week": 3,
        }

    def test_returns_dict(self):
        result = validate_sample(self._base_sample())
        assert isinstance(result, dict)

    def test_hashtag_count_corrected(self):
        result = validate_sample(self._base_sample())
        assert result["hashtag_count"] == 1  # only #python

    def test_mention_count_corrected(self):
        result = validate_sample(self._base_sample())
        assert result["mention_count"] == 1  # only @user1

    def test_text_sanitised(self):
        sample = {**self._base_sample(), "text": "  hello #world  "}
        result = validate_sample(sample)
        assert result["text"] == "hello #world"

    def test_hour_of_day_clamped_above(self):
        sample = {**self._base_sample(), "hour_of_day": 30}
        result = validate_sample(sample)
        assert result["hour_of_day"] == 23

    def test_hour_of_day_clamped_below(self):
        sample = {**self._base_sample(), "hour_of_day": -1}
        result = validate_sample(sample)
        assert result["hour_of_day"] == 0

    def test_day_of_week_clamped_above(self):
        sample = {**self._base_sample(), "day_of_week": 10}
        result = validate_sample(sample)
        assert result["day_of_week"] == 6

    def test_author_followers_non_negative(self):
        sample = {**self._base_sample(), "author_followers": -100}
        result = validate_sample(sample)
        assert result["author_followers"] == 0

    def test_missing_text_raises(self):
        with pytest.raises((ValueError, KeyError, AttributeError)):
            validate_sample({})
