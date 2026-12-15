"""Extended tests for app/circuit_breaker.py – CircuitBreaker state transitions."""

from __future__ import annotations

import pytest

from app.circuit_breaker import CircuitBreaker, CircuitOpenError, CircuitState


def _breaker(threshold: int = 3, recovery_timeout: float = 60.0) -> CircuitBreaker:
    return CircuitBreaker(failure_threshold=threshold, recovery_timeout=recovery_timeout)


class TestCircuitBreakerInitialState:
    def test_starts_closed(self) -> None:
        cb = _breaker()
        assert cb.state == CircuitState.CLOSED

    def test_is_closed_true(self) -> None:
        cb = _breaker()
        assert cb.is_closed is True

    def test_is_open_false(self) -> None:
        cb = _breaker()
        assert cb.is_open is False

    def test_failure_count_zero(self) -> None:
        cb = _breaker()
        assert cb.failure_count == 0


class TestCircuitBreakerFailures:
    def test_success_keeps_closed(self) -> None:
        cb = _breaker(threshold=3)
        cb.call(lambda: None)
        assert cb.is_closed

    def test_failures_below_threshold_remain_closed(self) -> None:
        cb = _breaker(threshold=3)
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(lambda: (_ for _ in ()).throw(ValueError("fail")))
        assert cb.is_closed

    def test_failures_at_threshold_open_circuit(self) -> None:
        cb = _breaker(threshold=3)
        for _ in range(3):
            with pytest.raises(ValueError):
                cb.call(_fail_fn)
        assert cb.is_open

    def test_open_circuit_raises_circuit_open_error(self) -> None:
        cb = _breaker(threshold=1)
        with pytest.raises(Exception):
            cb.call(_fail_fn)
        with pytest.raises(CircuitOpenError):
            cb.call(_fail_fn)

    def test_success_resets_failure_count(self) -> None:
        cb = _breaker(threshold=5)
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_fail_fn)
        cb.call(lambda: None)
        assert cb.failure_count == 0


class TestCircuitBreakerReset:
    def test_reset_closes_open_circuit(self) -> None:
        cb = _breaker(threshold=1)
        with pytest.raises(Exception):
            cb.call(_fail_fn)
        cb.reset()
        assert cb.is_closed

    def test_reset_clears_failure_count(self) -> None:
        cb = _breaker(threshold=3)
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_fail_fn)
        cb.reset()
        assert cb.failure_count == 0


def _fail_fn() -> None:
    raise ValueError("simulated failure")
