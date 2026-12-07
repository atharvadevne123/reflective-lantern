"""Tests for app.string_utils module."""

from __future__ import annotations

import pytest

from app.string_utils import (
    camel_to_snake,
    join_non_empty,
    pluralize,
    sanitize_identifier,
    slugify,
    snake_to_camel,
    truncate,
)


class TestTruncate:
    def test_short_string_unchanged(self) -> None:
        assert truncate("hello", 10) == "hello"

    def test_exact_length_unchanged(self) -> None:
        assert truncate("hello", 5) == "hello"

    def test_long_string_truncated(self) -> None:
        result = truncate("hello world", 8)
        assert len(result) == 8
        assert result.endswith("...")

    def test_custom_suffix(self) -> None:
        result = truncate("abcdefgh", 5, suffix="--")
        assert result == "abc--"

    def test_max_length_less_than_suffix_raises(self) -> None:
        with pytest.raises(ValueError):
            truncate("hello", 1, suffix="...")

    @pytest.mark.parametrize(
        ("text", "max_len", "expected_len"),
        [("a" * 50, 10, 10), ("short", 100, 5)],
    )
    def test_length_contract(self, text: str, max_len: int, expected_len: int) -> None:
        assert len(truncate(text, max_len)) == expected_len


class TestSlugify:
    def test_simple_string(self) -> None:
        assert slugify("Hello World") == "hello-world"

    def test_special_characters_removed(self) -> None:
        assert slugify("foo@bar!") == "foobar"

    def test_multiple_spaces_collapsed(self) -> None:
        assert slugify("a   b") == "a-b"

    def test_trailing_hyphens_stripped(self) -> None:
        result = slugify("  test  ")
        assert not result.startswith("-")
        assert not result.endswith("-")

    def test_unicode_normalised(self) -> None:
        result = slugify("café")
        assert result == "cafe"

    @pytest.mark.parametrize(
        ("input_text", "expected"),
        [
            ("My Title", "my-title"),
            ("hello-world", "hello-world"),
            ("123 abc", "123-abc"),
        ],
    )
    def test_parametrized(self, input_text: str, expected: str) -> None:
        assert slugify(input_text) == expected


class TestCamelToSnake:
    def test_simple(self) -> None:
        assert camel_to_snake("MyClass") == "my_class"

    def test_multiple_words(self) -> None:
        assert camel_to_snake("MyClassName") == "my_class_name"

    def test_already_snake(self) -> None:
        assert camel_to_snake("my_class") == "my_class"

    def test_all_caps_prefix(self) -> None:
        result = camel_to_snake("HTTPResponseCode")
        assert "http" in result

    @pytest.mark.parametrize(
        ("input_name", "expected"),
        [
            ("CamelCase", "camel_case"),
            ("camelCase", "camel_case"),
            ("simple", "simple"),
        ],
    )
    def test_parametrized(self, input_name: str, expected: str) -> None:
        assert camel_to_snake(input_name) == expected


class TestSnakeToCamel:
    def test_simple(self) -> None:
        assert snake_to_camel("my_var") == "myVar"

    def test_multiple_parts(self) -> None:
        assert snake_to_camel("my_variable_name") == "myVariableName"

    def test_single_word_unchanged(self) -> None:
        assert snake_to_camel("hello") == "hello"

    def test_leading_underscore(self) -> None:
        result = snake_to_camel("_private")
        assert isinstance(result, str)

    @pytest.mark.parametrize(
        ("snake", "camel"),
        [
            ("first_name", "firstName"),
            ("last_name", "lastName"),
            ("get_by_id", "getById"),
        ],
    )
    def test_parametrized(self, snake: str, camel: str) -> None:
        assert snake_to_camel(snake) == camel


class TestSanitizeIdentifier:
    def test_clean_string_unchanged(self) -> None:
        assert sanitize_identifier("valid_name") == "valid_name"

    def test_spaces_replaced(self) -> None:
        assert sanitize_identifier("my name") == "my_name"

    def test_special_chars_replaced(self) -> None:
        assert sanitize_identifier("a-b.c") == "a_b_c"

    def test_leading_digit_prefixed(self) -> None:
        result = sanitize_identifier("123abc")
        assert result.startswith("_")

    def test_empty_string_returns_underscore(self) -> None:
        assert sanitize_identifier("") == "_"

    @pytest.mark.parametrize(
        ("input_name", "expected"),
        [
            ("hello", "hello"),
            ("hello world", "hello_world"),
            ("9times", "_9times"),
        ],
    )
    def test_parametrized(self, input_name: str, expected: str) -> None:
        assert sanitize_identifier(input_name) == expected


class TestPadLeft:
    def test_pads_short_string(self) -> None:
        from app.string_utils import pad_left

        assert pad_left("hi", 5) == "   hi"

    def test_no_pad_needed(self) -> None:
        from app.string_utils import pad_left

        assert pad_left("hello", 5) == "hello"

    def test_already_longer(self) -> None:
        from app.string_utils import pad_left

        assert pad_left("toolong", 3) == "toolong"

    def test_custom_fill_char(self) -> None:
        from app.string_utils import pad_left

        assert pad_left("7", 3, "0") == "007"

    def test_invalid_fill_raises(self) -> None:
        from app.string_utils import pad_left

        with pytest.raises(ValueError):
            pad_left("x", 5, "ab")


class TestPadRight:
    def test_pads_short_string(self) -> None:
        from app.string_utils import pad_right

        assert pad_right("hi", 5) == "hi   "

    def test_no_pad_needed(self) -> None:
        from app.string_utils import pad_right

        assert pad_right("hello", 5) == "hello"

    def test_custom_fill_char(self) -> None:
        from app.string_utils import pad_right

        assert pad_right("x", 4, "-") == "x---"


class TestRemoveWhitespace:
    def test_removes_spaces(self) -> None:
        from app.string_utils import remove_whitespace

        assert remove_whitespace("h e l l o") == "hello"

    def test_removes_newlines(self) -> None:
        from app.string_utils import remove_whitespace

        assert remove_whitespace("a\nb\tc") == "abc"

    def test_empty_string(self) -> None:
        from app.string_utils import remove_whitespace

        assert remove_whitespace("") == ""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("  hello  ", "hello"), ("a b c", "abc"), ("no_spaces", "no_spaces")],
    )
    def test_parametrized(self, text: str, expected: str) -> None:
        from app.string_utils import remove_whitespace

        assert remove_whitespace(text) == expected


class TestFormatBytes:
    def test_bytes(self) -> None:
        from app.string_utils import format_bytes

        assert format_bytes(500) == "500.00 B"

    def test_kilobytes(self) -> None:
        from app.string_utils import format_bytes

        assert format_bytes(1024) == "1.00 KB"

    def test_megabytes(self) -> None:
        from app.string_utils import format_bytes

        assert format_bytes(1024 * 1024) == "1.00 MB"

    def test_zero(self) -> None:
        from app.string_utils import format_bytes

        assert format_bytes(0) == "0.00 B"

    def test_negative_raises(self) -> None:
        import pytest

        from app.string_utils import format_bytes

        with pytest.raises(ValueError):
            format_bytes(-1)

    def test_custom_precision(self) -> None:
        from app.string_utils import format_bytes

        result = format_bytes(1500, precision=1)
        assert "KB" in result


class TestFormatNumber:
    def test_basic(self) -> None:
        from app.string_utils import format_number

        assert format_number(1234.56) == "1,234.56"

    def test_zero_precision(self) -> None:
        from app.string_utils import format_number

        assert format_number(1000.0, precision=0) == "1,000"

    def test_custom_separator(self) -> None:
        from app.string_utils import format_number

        result = format_number(1000.0, thousands_sep=".")
        assert "." in result

    def test_negative_number(self) -> None:
        from app.string_utils import format_number

        assert format_number(-1000.0) == "-1,000.00"


class TestIsPalindrome:
    def test_simple_palindrome(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("racecar") is True

    def test_non_palindrome(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("hello") is False

    def test_case_insensitive(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("Racecar") is True

    def test_with_spaces(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("a man a plan a canal panama".replace(" ", "")) is True

    def test_empty_string(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("") is True

    def test_single_char(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("a") is True


class TestCountWords:
    def test_simple_sentence(self) -> None:
        from app.string_utils import count_words

        assert count_words("hello world") == 2

    def test_empty_string(self) -> None:
        from app.string_utils import count_words

        assert count_words("") == 0

    def test_whitespace_only(self) -> None:
        from app.string_utils import count_words

        assert count_words("   ") == 0

    def test_multiple_spaces(self) -> None:
        from app.string_utils import count_words

        assert count_words("one  two  three") == 3

    def test_single_word(self) -> None:
        from app.string_utils import count_words

        assert count_words("python") == 1


class TestStringUtilsEdgeCases:
    @pytest.mark.parametrize(
        "text,max_len,expected_end",
        [
            ("Hello World", 5, "..."),
            ("Hi", 10, "Hi"),
            ("", 5, ""),
        ],
    )
    def test_truncate_parametrized(self, text: str, max_len: int, expected_end: str) -> None:
        from app.string_utils import truncate

        result = truncate(text, max_len)
        if len(text) <= max_len:
            assert result == text
        else:
            assert result.endswith(expected_end)
            assert len(result) <= max_len + len(expected_end)

    @pytest.mark.parametrize(
        "size,expected_prefix",
        [
            (0, "0.00 B"),
            (1023, "1023.00 B"),
            (1024, "1.00 KB"),
            (1024 * 1024, "1.00 MB"),
        ],
    )
    def test_format_bytes_units(self, size: int, expected_prefix: str) -> None:
        from app.string_utils import format_bytes

        result = format_bytes(size)
        assert result == expected_prefix

    def test_is_palindrome_true(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("racecar") is True
        assert is_palindrome("madam") is True

    def test_is_palindrome_false(self) -> None:
        from app.string_utils import is_palindrome

        assert is_palindrome("hello") is False

    def test_remove_whitespace(self) -> None:
        from app.string_utils import remove_whitespace

        assert remove_whitespace("  hello   world  ") == "helloworld"

    @pytest.mark.parametrize(
        "snake,expected_camel",
        [
            ("hello_world", "helloWorld"),
            ("my_variable_name", "myVariableName"),
            ("single", "single"),
        ],
    )
    def test_snake_to_camel(self, snake: str, expected_camel: str) -> None:
        from app.string_utils import snake_to_camel

        assert snake_to_camel(snake) == expected_camel


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("hello world", False),
        ("racecar", True),
        ("A", True),
        ("abba", True),
        ("abcd", False),
    ],
)
def test_is_palindrome_parametrized(text: str, expected: bool) -> None:
    from app.string_utils import is_palindrome

    assert is_palindrome(text) == expected


@pytest.mark.parametrize(
    "text,expected_count",
    [
        ("hello world", 2),
        ("", 0),
        ("one", 1),
        ("a b c d", 4),
    ],
)
def test_count_words_parametrized(text: str, expected_count: int) -> None:
    from app.string_utils import count_words

    assert count_words(text) == expected_count


@pytest.mark.parametrize(
    "text,max_length,expected",
    [
        ("hello world", 5, "hello..."),
        ("hi", 10, "hi"),
        ("exactly5", 8, "exactly5"),
    ],
)
def test_truncate_parametrized(text: str, max_length: int, expected: str) -> None:
    from app.string_utils import truncate

    result = truncate(text, max_length)
    assert len(result) <= len(expected) + 3
    if len(text) <= max_length:
        assert result == text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello World", "hello-world"),
        ("Python Is Great", "python-is-great"),
        ("already-slug", "already-slug"),
    ],
)
def test_slugify_parametrized(text: str, expected: str) -> None:
    from app.string_utils import slugify

    result = slugify(text)
    assert result == expected


@pytest.mark.parametrize(
    "size,expected_unit",
    [
        (500, "B"),
        (1024, "KB"),
        (1024 * 1024, "MB"),
        (1024**3, "GB"),
    ],
)
def test_format_bytes_unit(size: int, expected_unit: str) -> None:
    from app.string_utils import format_bytes

    result = format_bytes(size)
    assert expected_unit in result


def test_mask_sensitive_long_string() -> None:
    from app.string_utils import mask_sensitive

    result = mask_sensitive("sk-proj-abcdef1234", visible_chars=4)
    assert result.endswith("1234")
    assert "*" in result
    assert "sk-proj" not in result


def test_mask_sensitive_short_string() -> None:
    from app.string_utils import mask_sensitive

    result = mask_sensitive("abc", visible_chars=4)
    assert result == "***"


def test_mask_sensitive_custom_char() -> None:
    from app.string_utils import mask_sensitive

    result = mask_sensitive("secret1234", visible_chars=4, mask_char="#")
    assert result == "######1234"


def test_wrap_lines_respects_width() -> None:
    from app.string_utils import wrap_lines

    text = "This is a long sentence that should be wrapped at a specific width."
    result = wrap_lines(text, width=20)
    for line in result.split("\n"):
        assert len(line) <= 20


def test_wrap_lines_preserves_content() -> None:
    from app.string_utils import wrap_lines

    text = "Hello world foo bar"
    result = wrap_lines(text, width=80)
    assert "Hello" in result
    assert "world" in result


class TestJoinNonEmpty:
    def test_joins_all_non_empty(self) -> None:
        assert join_non_empty(["a", "b", "c"]) == "a, b, c"

    def test_skips_empty_strings(self) -> None:
        assert join_non_empty(["a", "", "c"]) == "a, c"

    def test_custom_separator(self) -> None:
        assert join_non_empty(["x", "y"], sep=" | ") == "x | y"

    def test_all_empty_returns_empty_string(self) -> None:
        assert join_non_empty(["", ""]) == ""

    def test_empty_list(self) -> None:
        assert join_non_empty([]) == ""


class TestPluralize:
    def test_singular_count_one(self) -> None:
        assert pluralize("item", 1) == "item"

    def test_plural_count_zero(self) -> None:
        assert pluralize("item", 0) == "items"

    def test_plural_count_many(self) -> None:
        assert pluralize("cat", 3) == "cats"

    def test_explicit_plural_form(self) -> None:
        assert pluralize("child", 2, plural="children") == "children"

    def test_explicit_plural_singular_still_singular(self) -> None:
        assert pluralize("child", 1, plural="children") == "child"
