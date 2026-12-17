"""Extended tests for app.correlation_id – context manager and helpers."""

from __future__ import annotations

import threading

import pytest

from app.correlation_id import (
    clear_correlation_id,
    correlation_context,
    format_correlation_id,
    generate_trace_id,
    get_correlation_id,
    is_valid_uuid,
    new_correlation_id,
    parse_correlation_id,
    require_correlation_id,
    set_correlation_id,
    short_correlation_id,
)


class TestNewCorrelationId:
    def test_returns_string(self) -> None:
        cid = new_correlation_id()
        assert isinstance(cid, str)

    def test_unique_per_call(self) -> None:
        ids = {new_correlation_id() for _ in range(100)}
        assert len(ids) == 100

    def test_is_valid_uuid(self) -> None:
        cid = new_correlation_id()
        assert is_valid_uuid(cid)


class TestSetGetClear:
    def test_set_and_get(self) -> None:
        set_correlation_id("test-id-123")
        assert get_correlation_id() == "test-id-123"
        clear_correlation_id()

    def test_clear_removes_id(self) -> None:
        set_correlation_id("some-id")
        clear_correlation_id()
        assert get_correlation_id() is None

    def test_require_raises_when_not_set(self) -> None:
        clear_correlation_id()
        with pytest.raises((ValueError, RuntimeError, LookupError)):
            require_correlation_id()

    def test_require_returns_when_set(self) -> None:
        set_correlation_id("req-id-abc")
        result = require_correlation_id()
        assert result == "req-id-abc"
        clear_correlation_id()


class TestCorrelationContext:
    def test_context_manager_sets_id(self) -> None:
        with correlation_context("ctx-id") as cid:
            assert get_correlation_id() == "ctx-id"
            assert cid == "ctx-id"
        assert get_correlation_id() is None

    def test_context_manager_generates_id_when_none(self) -> None:
        with correlation_context() as cid:
            assert isinstance(cid, str)
            assert len(cid) > 0

    def test_thread_isolation(self) -> None:
        results: list[str | None] = []

        def worker() -> None:
            set_correlation_id("thread-id")
            results.append(get_correlation_id())
            clear_correlation_id()

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert results[0] == "thread-id"


class TestHelpers:
    def test_short_correlation_id_length(self) -> None:
        sid = short_correlation_id(8)
        assert len(sid) == 8

    @pytest.mark.parametrize("length", [4, 8, 12, 16])
    def test_short_id_various_lengths(self, length: int) -> None:
        assert len(short_correlation_id(length)) == length

    def test_format_adds_prefix(self) -> None:
        formatted = format_correlation_id("abc123", prefix="req-")
        assert formatted.startswith("req-")

    def test_generate_trace_id_non_empty(self) -> None:
        tid = generate_trace_id()
        assert isinstance(tid, str)
        assert len(tid) > 0

    def test_parse_removes_prefix(self) -> None:
        raw = parse_correlation_id("req-abc123", prefix="req-")
        assert not raw.startswith("req-")
