"""Tests for app.retry_utils module."""

from __future__ import annotations

import pytest

from app.retry_utils import (
    RetryError,
    compute_backoff_seconds,
    retry,
    retry_with_backoff,
)


class TestComputeBackoffSeconds:
    def test_first_attempt_returns_base(self) -> None:
        assert compute_backoff_seconds(1, base=1.0, multiplier=2.0) == pytest.approx(1.0)

    def test_second_attempt_doubles(self) -> None:
        assert compute_backoff_seconds(2, base=1.0, multiplier=2.0) == pytest.approx(2.0)

    def test_third_attempt_quadruples(self) -> None:
        assert compute_backoff_seconds(3, base=1.0, multiplier=2.0) == pytest.approx(4.0)

    def test_capped_at_max(self) -> None:
        assert compute_backoff_seconds(10, base=1.0, multiplier=2.0, cap=30.0) == pytest.approx(
            30.0
        )

    @pytest.mark.parametrize("attempt,expected", [(1, 0.5), (2, 1.0), (3, 2.0)])
    def test_parametrized_base_half(self, attempt: int, expected: float) -> None:
        assert compute_backoff_seconds(attempt, base=0.5, multiplier=2.0) == pytest.approx(expected)

    def test_cap_equals_base_always_returns_cap(self) -> None:
        for attempt in range(1, 6):
            assert compute_backoff_seconds(
                attempt, base=5.0, multiplier=2.0, cap=5.0
            ) == pytest.approx(5.0)


class TestRetry:
    def test_succeeds_on_first_try(self) -> None:
        result = retry(lambda: 42, attempts=3)
        assert result == 42

    def test_retries_until_success(self) -> None:
        call_count = {"n": 0}

        def flaky() -> int:
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise ValueError("not yet")
            return 99

        result = retry(flaky, attempts=3, exceptions=(ValueError,))
        assert result == 99

    def test_raises_retry_error_after_exhaustion(self) -> None:
        with pytest.raises(RetryError):
            retry(
                lambda: (_ for _ in ()).throw(ValueError("always")),
                attempts=3,
                exceptions=(ValueError,),
            )

    def test_zero_attempts_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            retry(lambda: 1, attempts=0)

    def test_passes_args_to_func(self) -> None:
        result = retry(lambda x, y: x + y, 3, 4, attempts=1)
        assert result == 7

    def test_only_retries_specified_exception(self) -> None:
        def raises_type_error() -> None:
            raise TypeError("wrong type")

        with pytest.raises(TypeError):
            retry(raises_type_error, attempts=3, exceptions=(ValueError,))

    def test_single_attempt(self) -> None:
        result = retry(lambda: "ok", attempts=1)
        assert result == "ok"

    @pytest.mark.parametrize("attempts", [1, 2, 5])
    def test_attempt_count_parametrized(self, attempts: int) -> None:
        counter = {"n": 0}

        def always_fail() -> None:
            counter["n"] += 1
            raise RuntimeError("fail")

        with pytest.raises(RetryError):
            retry(always_fail, attempts=attempts, exceptions=(RuntimeError,))
        assert counter["n"] == attempts


class TestRetryWithBackoff:
    def test_succeeds_immediately(self) -> None:
        result = retry_with_backoff(lambda: "done", attempts=3, base=0.001)
        assert result == "done"

    def test_retries_on_exception(self) -> None:
        state = {"n": 0}

        def flaky() -> str:
            state["n"] += 1
            if state["n"] < 2:
                raise ConnectionError("retry me")
            return "ok"

        result = retry_with_backoff(flaky, attempts=3, base=0.001, exceptions=(ConnectionError,))
        assert result == "ok"

    def test_raises_retry_error_after_exhaustion(self) -> None:
        with pytest.raises(RetryError):
            retry_with_backoff(
                lambda: (_ for _ in ()).throw(OSError("nope")),
                attempts=2,
                base=0.001,
                exceptions=(OSError,),
            )

    def test_zero_attempts_raises(self) -> None:
        with pytest.raises(ValueError):
            retry_with_backoff(lambda: 1, attempts=0)

    def test_non_retried_exception_propagates(self) -> None:
        with pytest.raises(KeyError):
            retry_with_backoff(
                lambda: (_ for _ in ()).throw(KeyError("k")),
                attempts=3,
                base=0.001,
                exceptions=(ValueError,),
            )


class TestRetryOnException:
    def test_succeeds_on_first_attempt(self) -> None:
        from app.retry_utils import retry_on_exception

        @retry_on_exception(exceptions=(ValueError,), attempts=3)
        def good() -> str:
            return "ok"

        assert good() == "ok"

    def test_retries_on_exception(self) -> None:
        from app.retry_utils import RetryError, retry_on_exception

        call_count = 0

        @retry_on_exception(exceptions=(ValueError,), attempts=3)
        def flaky() -> None:
            nonlocal call_count
            call_count += 1
            raise ValueError("fail")

        with pytest.raises(RetryError):
            flaky()
        assert call_count == 3

    def test_does_not_retry_unspecified_exception(self) -> None:
        from app.retry_utils import retry_on_exception

        @retry_on_exception(exceptions=(ValueError,), attempts=3)
        def raises_key_error() -> None:
            raise KeyError("not retried")

        with pytest.raises(KeyError):
            raises_key_error()

    def test_succeeds_after_initial_failures(self) -> None:
        from app.retry_utils import retry_on_exception

        attempts = 0

        @retry_on_exception(exceptions=(RuntimeError,), attempts=3)
        def eventually_ok() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError("not yet")
            return "done"

        assert eventually_ok() == "done"

    @pytest.mark.parametrize("max_attempts", [1, 2, 3])
    def test_all_attempts_exhausted(self, max_attempts: int) -> None:
        from app.retry_utils import RetryError, retry_on_exception

        @retry_on_exception(exceptions=(Exception,), attempts=max_attempts)
        def always_fails() -> None:
            raise RuntimeError("always")

        with pytest.raises(RetryError):
            always_fails()


class TestBoundedRetry:
    def test_success_on_first_attempt(self) -> None:
        from app.retry_utils import bounded_retry

        result = bounded_retry(lambda: 42)
        assert result == 42

    def test_retries_until_success(self) -> None:
        from app.retry_utils import bounded_retry

        call_count = [0]

        def flaky() -> int:
            call_count[0] += 1
            if call_count[0] < 3:
                raise ValueError("not yet")
            return 99

        result = bounded_retry(flaky, attempts=3)
        assert result == 99
        assert call_count[0] == 3

    def test_raises_retry_error_on_exhaustion(self) -> None:
        import pytest

        from app.retry_utils import RetryError, bounded_retry

        with pytest.raises(RetryError):
            bounded_retry(lambda: (_ for _ in ()).throw(ValueError("fail")), attempts=2)

    def test_passes_args_to_fn(self) -> None:
        from app.retry_utils import bounded_retry

        result = bounded_retry(lambda x, y: x + y, 3, 4)
        assert result == 7


class TestRetryEdgeCases:
    def test_single_attempt_succeeds(self) -> None:
        from app.retry_utils import retry

        result = retry(lambda: "ok", attempts=1)
        assert result == "ok"

    def test_retry_zero_attempts_raises_value_error(self) -> None:
        from app.retry_utils import retry

        with pytest.raises(ValueError, match="attempts"):
            retry(lambda: None, attempts=0)

    @pytest.mark.parametrize("attempts", [1, 2, 3, 5])
    def test_retry_always_fails_uses_all_attempts(self, attempts: int) -> None:
        from app.retry_utils import RetryError, retry

        call_count = [0]

        def counter() -> None:
            call_count[0] += 1
            raise RuntimeError("always")

        with pytest.raises(RetryError):
            retry(counter, attempts=attempts)
        assert call_count[0] == attempts

    def test_retry_passes_kwargs_to_func(self) -> None:
        from app.retry_utils import retry

        def adder(x: int, y: int = 0) -> int:
            return x + y

        result = retry(adder, 10, attempts=1, y=5)
        assert result == 15

    def test_compute_backoff_capped_at_max(self) -> None:
        from app.retry_utils import compute_backoff_seconds

        result = compute_backoff_seconds(100, base=1.0, multiplier=2.0, cap=30.0)
        assert result == 30.0

    def test_compute_backoff_first_attempt_equals_base(self) -> None:
        from app.retry_utils import compute_backoff_seconds

        result = compute_backoff_seconds(1, base=2.5)
        assert result == 2.5


# ---------------------------------------------------------------------------
# Additional parametrized tests appended by improvement bot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attempt,base,multiplier,cap,expected",
    [
        (1, 1.0, 2.0, 60.0, 1.0),
        (2, 1.0, 2.0, 60.0, 2.0),
        (3, 1.0, 2.0, 60.0, 4.0),
        (10, 1.0, 2.0, 30.0, 30.0),
    ],
)
def test_compute_backoff_parametrized(
    attempt: int, base: float, multiplier: float, cap: float, expected: float
) -> None:
    from app.retry_utils import compute_backoff_seconds

    result = compute_backoff_seconds(attempt, base=base, multiplier=multiplier, cap=cap)
    assert result == pytest.approx(expected)


def test_retry_succeeds_on_third_attempt() -> None:
    from app.retry_utils import retry

    call_count = [0]

    def flaky():
        call_count[0] += 1
        if call_count[0] < 3:
            raise ValueError("not yet")
        return "ok"

    result = retry(flaky, max_attempts=5, exceptions=(ValueError,))
    assert result == "ok"
    assert call_count[0] == 3


def test_retry_raises_after_max_attempts() -> None:
    from app.retry_utils import RetryError, retry

    def always_fails():
        raise RuntimeError("always")

    with pytest.raises((RetryError, RuntimeError)):
        retry(always_fails, max_attempts=2, exceptions=(RuntimeError,))


def test_bounded_retry_respects_max_attempts() -> None:
    from app.retry_utils import bounded_retry

    attempts = [0]

    def fails_once():
        attempts[0] += 1
        if attempts[0] < 2:
            raise ValueError("first")
        return "ok"

    result = bounded_retry(fails_once, max_attempts=3, exceptions=(ValueError,))
    assert result == "ok"
