"""Extended tests for app/retry_utils.py – compute_backoff_seconds, retry, retry_on_exception."""

from __future__ import annotations

import pytest

from app.retry_utils import RetryError, compute_backoff_seconds, retry, retry_on_exception


class TestComputeBackoffSeconds:
    def test_first_attempt_gives_base(self) -> None:
        assert compute_backoff_seconds(1, base=1.0, multiplier=2.0, cap=60.0) == pytest.approx(1.0)

    def test_second_attempt_doubles(self) -> None:
        assert compute_backoff_seconds(2, base=1.0, multiplier=2.0, cap=60.0) == pytest.approx(2.0)

    def test_third_attempt_quadruples(self) -> None:
        assert compute_backoff_seconds(3, base=1.0, multiplier=2.0, cap=60.0) == pytest.approx(4.0)

    def test_cap_limits_delay(self) -> None:
        # attempt=10 → 1 * 2^9 = 512, capped at 60
        result = compute_backoff_seconds(10, base=1.0, multiplier=2.0, cap=60.0)
        assert result == pytest.approx(60.0)

    def test_custom_base_and_multiplier(self) -> None:
        result = compute_backoff_seconds(1, base=2.0, multiplier=3.0, cap=100.0)
        assert result == pytest.approx(2.0)

    def test_cap_exactly_met(self) -> None:
        result = compute_backoff_seconds(1, base=5.0, multiplier=1.0, cap=5.0)
        assert result == pytest.approx(5.0)

    @pytest.mark.parametrize("attempt", [1, 2, 3, 5])
    def test_non_decreasing(self, attempt: int) -> None:
        delays = [compute_backoff_seconds(a, base=1.0, multiplier=2.0, cap=1000.0) for a in range(1, attempt + 1)]
        assert delays == sorted(delays)


class TestRetry:
    def test_success_on_first_try(self) -> None:
        result = retry(lambda: 42, attempts=3)
        assert result == 42

    def test_raises_on_all_failures(self) -> None:
        def always_fail():
            raise ValueError("fail")

        with pytest.raises((ValueError, RetryError)):
            retry(always_fail, attempts=3)

    def test_success_on_second_try(self) -> None:
        calls: list[int] = []

        def eventually_works():
            calls.append(1)
            if len(calls) < 2:
                raise ValueError("not ready")
            return "done"

        result = retry(eventually_works, attempts=3)
        assert result == "done"
        assert len(calls) == 2

    def test_non_matching_exception_not_retried(self) -> None:
        def raises_key_error():
            raise KeyError("key")

        with pytest.raises(KeyError):
            retry(raises_key_error, attempts=3, exceptions=(ValueError,))


class TestRetryOnException:
    def test_decorator_success(self) -> None:
        @retry_on_exception(attempts=3)
        def good():
            return "ok"

        assert good() == "ok"

    def test_decorator_reraises_on_exhaustion(self) -> None:
        @retry_on_exception(attempts=2)
        def bad():
            raise RuntimeError("boom")

        with pytest.raises((RuntimeError, RetryError)):
            bad()

    def test_decorator_retries_until_success(self) -> None:
        attempts: list[int] = []

        @retry_on_exception(attempts=5)
        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("not yet")
            return "success"

        result = flaky()
        assert result == "success"
        assert len(attempts) == 3
