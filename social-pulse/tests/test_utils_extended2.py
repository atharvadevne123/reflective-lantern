"""Extended tests for utility functions in utils.py."""

from __future__ import annotations

import time

import pytest

from app.utils import (
    Timer,
    batch_normalise,
    clamp,
    content_hash,
    flatten_dict,
    generate_request_id,
    normalise_text,
    safe_divide,
    safe_json_dumps,
    sanitize_text,
    truncate_text,
)


def test_generate_request_id_is_uuid_format() -> None:
    rid = generate_request_id()
    parts = rid.split("-")
    assert len(parts) == 5


def test_generate_request_ids_unique() -> None:
    ids = {generate_request_id() for _ in range(100)}
    assert len(ids) == 100


def test_normalise_text_lowercases() -> None:
    assert normalise_text("Hello World") == "hello world"


def test_normalise_text_collapses_whitespace() -> None:
    assert normalise_text("  foo   bar  ") == "foo bar"


def test_content_hash_is_64_chars() -> None:
    h = content_hash("test content")
    assert len(h) == 64


def test_content_hash_deterministic() -> None:
    assert content_hash("x") == content_hash("x")


def test_content_hash_different_inputs_differ() -> None:
    assert content_hash("a") != content_hash("b")


def test_clamp_within_range() -> None:
    assert clamp(5.0, 0.0, 10.0) == 5.0


def test_clamp_below_lo() -> None:
    assert clamp(-1.0, 0.0, 10.0) == 0.0


def test_clamp_above_hi() -> None:
    assert clamp(15.0, 0.0, 10.0) == 10.0


def test_timer_measures_elapsed() -> None:
    with Timer() as t:
        time.sleep(0.01)
    assert t.elapsed_ms >= 10.0


def test_safe_divide_normal() -> None:
    assert safe_divide(10.0, 2.0) == 5.0


def test_safe_divide_zero_denominator() -> None:
    assert safe_divide(10.0, 0.0) == 0.0


def test_safe_divide_custom_default() -> None:
    assert safe_divide(5.0, 0.0, default=-1.0) == -1.0


def test_truncate_text_short_unchanged() -> None:
    assert truncate_text("hi", max_chars=100) == "hi"


def test_truncate_text_long_adds_ellipsis() -> None:
    result = truncate_text("a" * 300, max_chars=10)
    assert len(result) == 10
    assert result.endswith("…")


def test_batch_normalise_applies_to_all() -> None:
    result = batch_normalise(["Hello", "WORLD"])
    assert result == ["hello", "world"]


def test_sanitize_text_strips() -> None:
    assert sanitize_text("  hello  ") == "hello"


def test_sanitize_text_truncates() -> None:
    result = sanitize_text("a" * 100, max_length=10)
    assert len(result) == 10


def test_flatten_dict_simple() -> None:
    result = flatten_dict({"a": 1, "b": 2})
    assert result == {"a": 1, "b": 2}


def test_flatten_dict_nested() -> None:
    result = flatten_dict({"a": {"b": {"c": 42}}})
    assert result == {"a.b.c": 42}


def test_flatten_dict_custom_sep() -> None:
    result = flatten_dict({"x": {"y": 1}}, sep="/")
    assert result == {"x/y": 1}


def test_safe_json_dumps_valid() -> None:
    assert safe_json_dumps({"key": "value"}) == '{"key": "value"}'


def test_safe_json_dumps_fallback() -> None:
    class NotSerializable:
        pass

    result = safe_json_dumps(NotSerializable())
    assert result == "{}"
