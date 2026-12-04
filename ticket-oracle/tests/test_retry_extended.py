"""Extended tests for ticket-oracle retry and circuit breaker utilities."""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from app.retry import CircuitBreaker, retry


class TestRetryDecoratorExtended:
    """Extended tests for the retry decorator."""

    def test_succeeds_on_first_attempt(self):
        call_count = 0

        @retry(max_attempts=3)
        def succeeds():
            nonlocal call_count
            call_count += 1
            return "ok"

        assert succeeds() == "ok"
        assert call_count == 1

    def test_retries_on_failure_then_succeeds(self):
        call_count = 0

        @retry(max_attempts=3, backoff_base=0.0)
        def fails_twice():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("transient")
            return "recovered"

        result = fails_twice()
        assert result == "recovered"
        assert call_count == 3

    def test_raises_after_max_attempts(self):
        call_count = 0

        @retry(max_attempts=3, backoff_base=0.0)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise ValueError("permanent")

        with pytest.raises(ValueError, match="permanent"):
            always_fails()
        assert call_count == 3

    def test_specific_exception_type_retried(self):
        call_count = 0

        @retry(max_attempts=3, backoff_base=0.0, exceptions=(ValueError,))
        def fails_with_value_error():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ValueError("retryable")
            return "done"

        assert fails_with_value_error() == "done"

    def test_other_exception_not_retried(self):
        call_count = 0

        @retry(max_attempts=3, backoff_base=0.0, exceptions=(ValueError,))
        def fails_with_runtime():
            nonlocal call_count
            call_count += 1
            raise RuntimeError("non-retryable")

        with pytest.raises(RuntimeError):
            fails_with_runtime()
        assert call_count == 1

    def test_preserves_function_name(self):
        @retry(max_attempts=2, backoff_base=0.0)
        def my_func():
            return 42

        assert my_func.__name__ == "my_func"

    def test_max_attempts_one_no_retry(self):
        call_count = 0

        @retry(max_attempts=1, backoff_base=0.0)
        def always_fails():
            nonlocal call_count
            call_count += 1
            raise ValueError("fail")

        with pytest.raises(ValueError):
            always_fails()
        assert call_count == 1

    def test_passes_args_to_function(self):
        @retry(max_attempts=2, backoff_base=0.0)
        def add(x, y):
            return x + y

        assert add(3, 4) == 7

    def test_passes_kwargs_to_function(self):
        @retry(max_attempts=2, backoff_base=0.0)
        def greet(name="world"):
            return f"hello {name}"

        assert greet(name="test") == "hello test"

    def test_max_two_attempts(self):
        call_count = 0

        @retry(max_attempts=2, backoff_base=0.0)
        def fail_once():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("first fail")
            return "ok"

        result = fail_once()
        assert result == "ok"
        assert call_count == 2


class TestCircuitBreakerExtended:
    """Extended tests for CircuitBreaker."""

    def test_initial_state_closed(self):
        cb = CircuitBreaker()
        assert cb.is_open is False

    def test_opens_after_threshold(self):
        cb = CircuitBreaker(failure_threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.is_open is True

    def test_does_not_open_below_threshold(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(4):
            cb.record_failure()
        assert cb.is_open is False

    def test_success_resets_failures(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(3):
            cb.record_failure()
        cb.record_success()
        assert cb.is_open is False
        cb.record_failure()  # starts fresh
        assert cb.is_open is False

    def test_call_raises_when_open(self):
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        with pytest.raises(RuntimeError, match="Circuit breaker is open"):
            cb.call(lambda: "result")

    def test_call_executes_when_closed(self):
        cb = CircuitBreaker()
        result = cb.call(lambda: 42)
        assert result == 42

    def test_call_records_failure_on_exception(self):
        cb = CircuitBreaker(failure_threshold=5)
        with pytest.raises(ValueError):
            cb.call(lambda: (_ for _ in ()).throw(ValueError("test")))
        assert cb._failures == 1

    def test_call_records_success_on_ok(self):
        cb = CircuitBreaker(failure_threshold=5)
        for _ in range(3):
            cb.record_failure()
        cb.call(lambda: None)
        assert cb._failures == 0

    def test_recovers_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        assert cb.is_open is True
        time.sleep(0.02)
        assert cb.is_open is False

    def test_half_open_allows_call(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        result = cb.call(lambda: "recovered")
        assert result == "recovered"

    def test_custom_failure_threshold(self):
        cb = CircuitBreaker(failure_threshold=10)
        for _ in range(9):
            cb.record_failure()
        assert cb.is_open is False
        cb.record_failure()
        assert cb.is_open is True

    def test_multiple_successes_keep_closed(self):
        cb = CircuitBreaker()
        for _ in range(10):
            cb.record_success()
        assert cb.is_open is False

    @pytest.mark.parametrize("threshold", [1, 2, 5, 10])
    def test_threshold_values(self, threshold):
        cb = CircuitBreaker(failure_threshold=threshold)
        for _ in range(threshold - 1):
            cb.record_failure()
        assert cb.is_open is False
        cb.record_failure()
        assert cb.is_open is True
