"""Extended tests for social-pulse shared utility functions."""

from __future__ import annotations

import time

import pytest

from app.utils import (
    Timer,
    batch_normalise,
    clamp,
    content_hash,
    generate_request_id,
    normalise_text,
    safe_divide,
    safe_json_dumps,
    sanitize_text,
    truncate_text,
)


class TestGenerateRequestId:
    def test_returns_string(self):
        assert isinstance(generate_request_id(), str)

    def test_uuid_format(self):
        rid = generate_request_id()
        parts = rid.split("-")
        assert len(parts) == 5

    def test_unique_on_each_call(self):
        ids = {generate_request_id() for _ in range(100)}
        assert len(ids) == 100


class TestNormaliseText:
    def test_lowercases_text(self):
        assert normalise_text("HELLO WORLD") == "hello world"

    def test_collapses_whitespace(self):
        assert normalise_text("hello   world") == "hello world"

    def test_strips_leading_trailing(self):
        assert normalise_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert normalise_text("") == ""

    def test_tabs_collapsed(self):
        assert normalise_text("a\t\tb") == "a b"

    def test_newlines_collapsed(self):
        assert normalise_text("line1\nline2") == "line1 line2"

    def test_idempotent(self):
        text = "Hello World"
        assert normalise_text(normalise_text(text)) == normalise_text(text)

    def test_lru_cache_hit(self):
        text = "cached-text-unique-12345"
        result1 = normalise_text(text)
        result2 = normalise_text(text)
        assert result1 == result2


class TestContentHash:
    def test_returns_64_char_hex(self):
        h = content_hash("hello")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_same_input_same_hash(self):
        assert content_hash("hello") == content_hash("hello")

    def test_different_inputs_different_hashes(self):
        assert content_hash("hello") != content_hash("world")

    def test_empty_string_has_hash(self):
        h = content_hash("")
        assert len(h) == 64

    def test_unicode_handled(self):
        h = content_hash("héllo wörld")
        assert len(h) == 64

    def test_long_text_hashed(self):
        h = content_hash("x" * 10000)
        assert len(h) == 64


class TestClamp:
    @pytest.mark.parametrize(
        "value,lo,hi,expected",
        [
            (5.0, 0.0, 10.0, 5.0),
            (-5.0, 0.0, 10.0, 0.0),
            (15.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 1.0, 0.0),
            (1.0, 0.0, 1.0, 1.0),
        ],
    )
    def test_various_values(self, value, lo, hi, expected):
        assert clamp(value, lo, hi) == expected

    def test_at_lower_bound(self):
        assert clamp(0.0, 0.0, 1.0) == 0.0

    def test_at_upper_bound(self):
        assert clamp(1.0, 0.0, 1.0) == 1.0

    def test_negative_range(self):
        assert clamp(-5.0, -10.0, -1.0) == -5.0

    def test_lo_equals_hi(self):
        assert clamp(50.0, 5.0, 5.0) == 5.0


class TestTimer:
    def test_elapsed_positive(self):
        with Timer() as t:
            time.sleep(0.01)
        assert t.elapsed_ms > 0.0

    def test_elapsed_in_milliseconds(self):
        with Timer() as t:
            time.sleep(0.05)
        assert t.elapsed_ms >= 40.0

    def test_elapsed_accessible_after_context(self):
        t = Timer()
        with t:
            pass
        assert isinstance(t.elapsed_ms, float)

    def test_zero_elapsed_before_context(self):
        t = Timer()
        assert t.elapsed_ms == 0.0

    def test_nested_timers_independent(self):
        with Timer() as outer:
            with Timer() as inner:
                time.sleep(0.01)
        assert outer.elapsed_ms >= inner.elapsed_ms


class TestSafeDivide:
    def test_normal_division(self):
        assert safe_divide(10.0, 2.0) == pytest.approx(5.0)

    def test_zero_denominator_returns_default(self):
        assert safe_divide(10.0, 0.0) == 0.0

    def test_custom_default(self):
        assert safe_divide(5.0, 0.0, default=-1.0) == -1.0

    def test_negative_values(self):
        assert safe_divide(-10.0, 2.0) == pytest.approx(-5.0)

    def test_zero_numerator(self):
        assert safe_divide(0.0, 5.0) == 0.0


class TestTruncateText:
    def test_short_text_unchanged(self):
        text = "short text"
        assert truncate_text(text, max_chars=100) == text

    def test_exact_length_unchanged(self):
        text = "x" * 280
        assert truncate_text(text, max_chars=280) == text

    def test_long_text_truncated(self):
        text = "x" * 500
        result = truncate_text(text, max_chars=100)
        assert len(result) == 100

    def test_truncated_ends_with_ellipsis(self):
        text = "a" * 300
        result = truncate_text(text, max_chars=100)
        assert result.endswith("…")

    def test_empty_string(self):
        assert truncate_text("", max_chars=10) == ""

    def test_custom_max_chars(self):
        text = "hello world"
        result = truncate_text(text, max_chars=5)
        assert len(result) == 5


class TestBatchNormalise:
    def test_normalises_all_texts(self):
        texts = ["HELLO", "WORLD"]
        result = batch_normalise(texts)
        assert result == ["hello", "world"]

    def test_empty_list_returns_empty(self):
        assert batch_normalise([]) == []

    def test_preserves_order(self):
        texts = ["C", "A", "B"]
        result = batch_normalise(texts)
        assert result == ["c", "a", "b"]

    def test_single_text(self):
        assert batch_normalise(["  Test  "]) == ["test"]


class TestSanitizeText:
    def test_strips_whitespace(self):
        assert sanitize_text("  hello  ") == "hello"

    def test_enforces_max_length(self):
        result = sanitize_text("x" * 5000, max_length=100)
        assert len(result) == 100

    def test_short_text_unchanged(self):
        assert sanitize_text("short") == "short"

    def test_empty_string(self):
        assert sanitize_text("") == ""

    def test_default_max_2000(self):
        long_text = "x" * 3000
        result = sanitize_text(long_text)
        assert len(result) == 2000


class TestSafeJsonDumps:
    def test_valid_dict(self):
        result = safe_json_dumps({"a": 1})
        assert '"a"' in result

    def test_valid_list(self):
        result = safe_json_dumps([1, 2, 3])
        assert "1" in result

    def test_non_serializable_returns_default(self):
        result = safe_json_dumps(object())
        assert result == "{}"

    def test_custom_default(self):
        result = safe_json_dumps(object(), default="null")
        assert result == "null"

    def test_empty_dict(self):
        result = safe_json_dumps({})
        assert result == "{}"

    def test_nested_structure(self):
        data = {"a": {"b": [1, 2, 3]}}
        result = safe_json_dumps(data)
        assert '"b"' in result
