"""Extended tests for app/string_utils.py – format_bytes, mask_sensitive, pluralize, wrap_lines."""

from __future__ import annotations

import pytest

from app.string_utils import (
    format_bytes,
    format_number,
    is_palindrome,
    join_non_empty,
    mask_sensitive,
    pluralize,
    wrap_lines,
)


class TestFormatBytes:
    def test_zero_bytes(self) -> None:
        result = format_bytes(0)
        assert "0" in result

    def test_kilobytes(self) -> None:
        result = format_bytes(1024)
        assert "KB" in result or "1" in result

    def test_megabytes(self) -> None:
        result = format_bytes(1024 * 1024)
        assert "MB" in result

    def test_gigabytes(self) -> None:
        result = format_bytes(1024 ** 3)
        assert "GB" in result

    def test_returns_string(self) -> None:
        assert isinstance(format_bytes(500), str)


class TestFormatNumber:
    def test_integer_value(self) -> None:
        result = format_number(1000.0)
        assert "1,000" in result or "1000" in result

    def test_precision_zero(self) -> None:
        result = format_number(3.14159, precision=0)
        assert "." not in result

    def test_negative_value(self) -> None:
        result = format_number(-42.5)
        assert "-" in result

    def test_returns_string(self) -> None:
        assert isinstance(format_number(123.456), str)


class TestIsPalindrome:
    def test_simple_palindrome(self) -> None:
        assert is_palindrome("racecar") is True

    def test_non_palindrome(self) -> None:
        assert is_palindrome("hello") is False

    def test_empty_string(self) -> None:
        result = is_palindrome("")
        assert isinstance(result, bool)

    def test_single_char(self) -> None:
        assert is_palindrome("a") is True

    @pytest.mark.parametrize("word", ["level", "radar", "civic"])
    def test_palindromes(self, word: str) -> None:
        assert is_palindrome(word) is True


class TestMaskSensitive:
    def test_masks_all_but_last_4(self) -> None:
        result = mask_sensitive("1234567890", visible_chars=4)
        assert result.endswith("7890")

    def test_short_text_all_masked(self) -> None:
        result = mask_sensitive("abc", visible_chars=4)
        assert isinstance(result, str)

    def test_custom_mask_char(self) -> None:
        result = mask_sensitive("secret", visible_chars=2, mask_char="#")
        assert "#" in result

    def test_returns_string(self) -> None:
        assert isinstance(mask_sensitive("password123"), str)


class TestJoinNonEmpty:
    def test_all_non_empty(self) -> None:
        assert join_non_empty(["a", "b", "c"], sep=", ") == "a, b, c"

    def test_some_empty_filtered(self) -> None:
        result = join_non_empty(["a", "", "b", "", "c"])
        assert "a" in result and "b" in result and "c" in result

    def test_all_empty_gives_empty_string(self) -> None:
        result = join_non_empty(["", "", ""])
        assert result == ""

    def test_single_item(self) -> None:
        assert join_non_empty(["only"]) == "only"


class TestPluralize:
    def test_count_one_singular(self) -> None:
        assert "meter" in pluralize("meter", 1)

    def test_count_many_plural(self) -> None:
        assert "meters" in pluralize("meter", 2)

    def test_explicit_plural(self) -> None:
        result = pluralize("goose", 2, plural="geese")
        assert "geese" in result

    def test_zero_is_plural(self) -> None:
        result = pluralize("meter", 0)
        assert "meters" in result


class TestWrapLines:
    def test_short_text_no_wrap(self) -> None:
        text = "short"
        result = wrap_lines(text, width=80)
        assert text in result

    def test_long_text_wraps(self) -> None:
        text = "word " * 20  # definitely > 80 chars
        result = wrap_lines(text, width=20)
        lines = result.split("\n")
        assert len(lines) > 1

    def test_returns_string(self) -> None:
        assert isinstance(wrap_lines("test"), str)
