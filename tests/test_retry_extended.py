"""Extended tests for app/retry.py."""

from __future__ import annotations

import pytest

from app.retry import (
    is_transient,
    retry,
    retry_count,
    retry_with_fallback,
    with_retry,
)


def test_retry_succeeds_on_first_try():
    calls = []

    @retry(max_attempts=3)
    def fn():
        calls.append(1)
        return 42

    assert fn() == 42
    assert len(calls) == 1


def test_retry_retries_on_allowed_exception(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    counter = {"n": 0}

    @retry(exceptions=(ValueError,), max_attempts=3, base_delay=0.0)
    def flaky():
        counter["n"] += 1
        if counter["n"] < 3:
            raise ValueError("fail")
        return "ok"

    assert flaky() == "ok"
    assert counter["n"] == 3


def test_retry_raises_after_max_attempts(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)

    @retry(exceptions=(RuntimeError,), max_attempts=2, base_delay=0.0)
    def always_fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        always_fail()


def test_retry_does_not_catch_unlisted_exception(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)

    @retry(exceptions=(ValueError,), max_attempts=3, base_delay=0.0)
    def wrong_exc():
        raise TypeError("type error")

    with pytest.raises(TypeError):
        wrong_exc()


def test_with_retry_success(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    result = with_retry(lambda: 99, max_attempts=3)
    assert result == 99


def test_retry_with_fallback_on_failure(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)

    def always_fail():
        raise RuntimeError("fail")

    result = retry_with_fallback(always_fail, "fallback", max_attempts=2)
    assert result == "fallback"


def test_retry_count_returns_attempt_number(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    counter = {"n": 0}

    def fn():
        counter["n"] += 1
        if counter["n"] < 2:
            raise ValueError("not yet")
        return "done"

    result, attempts = retry_count(fn, exceptions=(ValueError,), max_attempts=3)
    assert result == "done"
    assert attempts == 2


def test_is_transient_connection_error():
    assert is_transient(ConnectionError("connection refused"))


def test_is_transient_timeout_error():
    assert is_transient(TimeoutError("timeout"))


def test_is_transient_false_for_value_error():
    assert not is_transient(ValueError("bad value"))
