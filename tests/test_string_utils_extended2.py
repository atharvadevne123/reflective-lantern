"""Extended tests for string_utils module."""
import pytest
from app.string_utils import (
    camel_to_snake,
    snake_to_camel,
    slugify,
    format_bytes,
    pluralize,
    mask_sensitive,
    truncate,
    is_palindrome,
    count_words,
)


class TestCamelToSnake:
    def test_basic(self):
        assert camel_to_snake("HelloWorld") == "hello_world"

    def test_already_snake(self):
        assert camel_to_snake("hello_world") == "hello_world"

    def test_all_caps(self):
        result = camel_to_snake("HTML")
        assert result == result.lower()


class TestSnakeToCamel:
    def test_basic(self):
        assert snake_to_camel("hello_world") == "helloWorld"

    def test_single_word(self):
        assert snake_to_camel("hello") == "hello"

    def test_multiple_parts(self):
        assert snake_to_camel("one_two_three") == "oneTwoThree"


class TestSlugify:
    def test_spaces_to_hyphens(self):
        assert slugify("Hello World") == "hello-world"

    def test_special_chars_removed(self):
        result = slugify("Hello World!")
        assert "!" not in result

    def test_lowercased(self):
        assert slugify("UPPER") == "upper"


class TestFormatBytes:
    def test_kilobytes(self):
        assert format_bytes(1024) == "1.00 KB"

    def test_megabytes(self):
        assert format_bytes(1024 * 1024) == "1.00 MB"

    def test_zero(self):
        result = format_bytes(0)
        assert "0" in result


class TestPluralize:
    def test_singular(self):
        assert pluralize("item", 1) == "item"

    def test_plural(self):
        assert pluralize("item", 2) == "items"

    def test_zero_is_plural(self):
        assert pluralize("item", 0) == "items"


class TestMaskSensitive:
    def test_masks_most_chars(self):
        result = mask_sensitive("secret123")
        assert "*" in result

    def test_keeps_some_chars(self):
        result = mask_sensitive("secret123")
        assert len(result) == len("secret123")


class TestTruncate:
    def test_short_string_unchanged(self):
        assert truncate("hi", 10) == "hi"

    def test_truncated_with_ellipsis(self):
        result = truncate("hello world", 8)
        assert result.endswith("...")
        assert len(result) <= 8

    def test_exact_length(self):
        result = truncate("hello", 5)
        assert result == "hello"


class TestIsPalindrome:
    def test_palindrome(self):
        assert is_palindrome("racecar") is True

    def test_not_palindrome(self):
        assert is_palindrome("hello") is False

    def test_single_char(self):
        assert is_palindrome("a") is True


class TestCountWords:
    def test_three_words(self):
        assert count_words("hello world foo") == 3

    def test_empty_string(self):
        assert count_words("") == 0

    def test_single_word(self):
        assert count_words("hello") == 1
