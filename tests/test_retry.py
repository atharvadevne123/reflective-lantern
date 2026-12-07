"""Tests for app.retry module."""

from __future__ import annotations

import pytest

from app.retry import retry, retry_on_network_error


class _Boom(Exception):
    pass


class _Other(Exception):
    pass


def _make_flaky(fail_times: int, exc: type = _Boom) -> None:
    """Return a function that raises exc for the first fail_times calls."""
    calls = [0]

    def fn() -> None:
        calls[0] += 1
        if calls[0] <= fail_times:
            raise exc(f"fail #{calls[0]}")
        return "ok"

    return fn


@pytest.mark.parametrize(
    "fail_times,max_attempts,expected",
    [
        (0, 3, "ok"),
        (1, 3, "ok"),
        (2, 3, "ok"),
    ],
)
def test_retry_succeeds_after_failures(fail_times, max_attempts, expected, monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    fn = _make_flaky(fail_times)
    wrapped = retry(exceptions=(_Boom,), max_attempts=max_attempts, base_delay=0)(fn)
    assert wrapped() == expected


def test_retry_raises_after_max_attempts(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    fn = _make_flaky(5)
    wrapped = retry(exceptions=(_Boom,), max_attempts=3, base_delay=0)(fn)
    with pytest.raises(_Boom):
        wrapped()


def test_retry_does_not_catch_unlisted_exceptions(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    fn = _make_flaky(1, exc=_Other)
    wrapped = retry(exceptions=(_Boom,), max_attempts=3, base_delay=0)(fn)
    with pytest.raises(_Other):
        wrapped()


def test_retry_preserves_function_name() -> None:
    def my_func() -> None:
        return 1

    wrapped = retry()(my_func)
    assert wrapped.__name__ == "my_func"


def test_retry_passes_args_and_kwargs(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = [0]

    @retry(exceptions=(_Boom,), max_attempts=2, base_delay=0)
    def add(a, b=0) -> None:
        calls[0] += 1
        if calls[0] == 1:
            raise _Boom()
        return a + b

    assert add(3, b=4) == 7


def test_retry_on_network_error_returns_callable() -> None:
    decorator = retry_on_network_error(max_attempts=2, base_delay=0)
    assert callable(decorator)


def test_retry_on_network_error_retries_on_connection_error(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = [0]

    @retry_on_network_error(max_attempts=3, base_delay=0)
    def flaky() -> None:
        calls[0] += 1
        if calls[0] < 3:
            raise ConnectionError("timeout")
        return "done"

    assert flaky() == "done"
    assert calls[0] == 3


@pytest.mark.parametrize("max_attempts", [1, 2, 5])
def test_retry_attempt_count_respected(max_attempts, monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = [0]

    @retry(exceptions=(_Boom,), max_attempts=max_attempts, base_delay=0)
    def always_fail() -> None:
        calls[0] += 1
        raise _Boom()

    with pytest.raises(_Boom):
        always_fail()
    assert calls[0] == max_attempts


class TestBackoffTiming:
    """Verify the delay schedule without paying real wall-clock time."""

    @staticmethod
    def _record_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
        recorded: list[float] = []
        monkeypatch.setattr("app.retry.time.sleep", recorded.append)
        return recorded

    def test_delay_grows_between_attempts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps = self._record_sleeps(monkeypatch)

        @retry(exceptions=(_Boom,), max_attempts=4, base_delay=1.0, backoff=2.0, jitter=0.0)
        def always_fails() -> None:
            raise _Boom("down")

        with pytest.raises(_Boom):
            always_fails()
        assert sleeps == sorted(sleeps)
        assert len(sleeps) == 3

    def test_no_sleep_after_final_attempt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps = self._record_sleeps(monkeypatch)

        @retry(exceptions=(_Boom,), max_attempts=3, base_delay=1.0, jitter=0.0)
        def always_fails() -> None:
            raise _Boom("down")

        with pytest.raises(_Boom):
            always_fails()
        # Three attempts means only two waits.
        assert len(sleeps) == 2

    def test_delay_is_capped_by_max_delay(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps = self._record_sleeps(monkeypatch)

        @retry(
            exceptions=(_Boom,),
            max_attempts=6,
            base_delay=1.0,
            max_delay=3.0,
            backoff=10.0,
            jitter=0.0,
        )
        def always_fails() -> None:
            raise _Boom("down")

        with pytest.raises(_Boom):
            always_fails()
        assert all(delay <= 3.0 for delay in sleeps)

    def test_no_sleep_when_first_attempt_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleeps = self._record_sleeps(monkeypatch)

        @retry(exceptions=(_Boom,), max_attempts=3)
        def succeeds() -> str:
            return "ok"

        assert succeeds() == "ok"
        assert sleeps == []


class TestRetrySemantics:
    def test_recovers_before_exhausting_attempts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry(exceptions=(_Boom,), max_attempts=5)
        def flaky() -> str:
            calls[0] += 1
            if calls[0] < 3:
                raise _Boom("not yet")
            return "recovered"

        assert flaky() == "recovered"
        assert calls[0] == 3

    def test_unlisted_exception_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry(exceptions=(_Boom,), max_attempts=5)
        def wrong_error() -> None:
            calls[0] += 1
            raise _Other("different")

        with pytest.raises(_Other):
            wrong_error()
        assert calls[0] == 1

    def test_final_exception_is_the_last_one_raised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry(exceptions=(_Boom,), max_attempts=3)
        def numbered() -> None:
            calls[0] += 1
            raise _Boom(f"attempt {calls[0]}")

        with pytest.raises(_Boom, match="attempt 3"):
            numbered()

    def test_arguments_forwarded_on_every_attempt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        seen: list[tuple] = []

        @retry(exceptions=(_Boom,), max_attempts=3)
        def takes_args(a: int, b: int = 0) -> int:
            seen.append((a, b))
            if len(seen) < 2:
                raise _Boom("retry")
            return a + b

        assert takes_args(2, b=3) == 5
        assert seen == [(2, 3), (2, 3)]

    def test_preserves_function_metadata(self) -> None:
        @retry(exceptions=(_Boom,))
        def documented() -> None:
            """Keep this docstring."""

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Keep this docstring."

    def test_single_attempt_never_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry(exceptions=(_Boom,), max_attempts=1)
        def once() -> None:
            calls[0] += 1
            raise _Boom("only once")

        with pytest.raises(_Boom):
            once()
        assert calls[0] == 1


class TestRetryOnNetworkError:
    def test_retries_connection_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry_on_network_error(max_attempts=3)
        def flaky() -> str:
            calls[0] += 1
            if calls[0] < 3:
                raise ConnectionError("refused")
            return "connected"

        assert flaky() == "connected"

    def test_retries_timeout_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry_on_network_error(max_attempts=3)
        def slow() -> str:
            calls[0] += 1
            if calls[0] < 2:
                raise TimeoutError("timed out")
            return "done"

        assert slow() == "done"
        assert calls[0] == 2

    def test_does_not_retry_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry_on_network_error(max_attempts=3)
        def bad_input() -> None:
            calls[0] += 1
            raise ValueError("not a network problem")

        with pytest.raises(ValueError):
            bad_input()
        assert calls[0] == 1


def test_retry_succeeds_on_first_attempt(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)

    @retry(exceptions=(_Boom,), max_attempts=3, base_delay=0)
    def always_succeed() -> None:
        return 42

    assert always_succeed() == 42


@pytest.mark.parametrize("return_val", [0, "ok", [], {"k": "v"}])
def test_retry_returns_correct_value(return_val, monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)

    @retry(exceptions=(_Boom,), max_attempts=1, base_delay=0)
    def fn() -> None:
        return return_val

    assert fn() == return_val


@pytest.mark.parametrize("max_attempts", [1, 2, 3, 5])
def test_retry_exhausts_exactly_max_attempts(max_attempts: int, monkeypatch) -> None:
    """retry raises after exactly max_attempts failed calls."""
    monkeypatch.setattr("time.sleep", lambda _: None)
    call_count = 0

    @retry(exceptions=(_Boom,), max_attempts=max_attempts, base_delay=0)
    def always_fail() -> None:
        nonlocal call_count
        call_count += 1
        raise _Boom("fail")

    with pytest.raises(_Boom):
        always_fail()
    assert call_count == max_attempts


@pytest.mark.parametrize("exc_class", [ValueError, RuntimeError, KeyError])
def test_retry_does_not_catch_unregistered_exceptions(exc_class: type, monkeypatch) -> None:
    """retry only catches the exceptions listed in its exceptions parameter."""
    monkeypatch.setattr("time.sleep", lambda _: None)

    @retry(exceptions=(_Boom,), max_attempts=3, base_delay=0)
    def raise_other() -> None:
        raise exc_class("not retried")

    with pytest.raises(exc_class):
        raise_other()


@pytest.mark.parametrize("max_attempts", [1, 2, 3, 5])
def test_retry_succeeds_on_first_try_no_sleep(max_attempts: int, monkeypatch) -> None:
    """When the function succeeds immediately, no sleep occurs regardless of max_attempts."""
    from app.retry import retry

    sleep_calls = []
    monkeypatch.setattr("time.sleep", lambda d: sleep_calls.append(d))

    @retry(exceptions=(Exception,), max_attempts=max_attempts, base_delay=0.1)
    def ok() -> None:
        return 42

    assert ok() == 42
    assert sleep_calls == []


@pytest.mark.parametrize("n_failures", [1, 2, 3])
def test_retry_attempt_count_on_eventual_success(n_failures: int, monkeypatch) -> None:
    """retry invokes the function exactly n_failures + 1 times when it fails n_failures times."""
    from app.retry import retry

    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = []

    @retry(exceptions=(_Boom,), max_attempts=n_failures + 1, base_delay=0)
    def flaky() -> None:
        calls.append(1)
        if len(calls) <= n_failures:
            raise _Boom("fail")
        return "done"

    result = flaky()
    assert result == "done"
    assert len(calls) == n_failures + 1


class TestRetryNetworkError:
    def test_retry_on_network_error_returns_value(self, monkeypatch) -> None:
        from app.retry import retry_on_network_error

        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry_on_network_error(max_attempts=3)
        def fetch() -> None:
            return "data"

        assert fetch() == "data"

    @pytest.mark.parametrize("attempts", [1, 2, 3])
    def test_retry_on_network_error_propagates_after_exhaustion(
        self, attempts: int, monkeypatch
    ) -> None:
        from app.retry import retry_on_network_error

        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry_on_network_error(max_attempts=attempts)
        def always_fail() -> None:
            raise ConnectionError("network down")

        with pytest.raises(ConnectionError):
            always_fail()


class TestRetrySucceedsOnFirstAttempt:
    def test_successful_function_not_retried(self, monkeypatch) -> None:
        from app.retry import retry

        call_count = [0]
        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry(max_attempts=3)
        def succeed() -> None:
            call_count[0] += 1
            return "ok"

        result = succeed()
        assert result == "ok"
        assert call_count[0] == 1

    def test_retry_respects_max_attempts(self, monkeypatch) -> None:
        from app.retry import retry

        call_count = [0]
        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry(exceptions=(ValueError,), max_attempts=3)
        def always_fail() -> None:
            call_count[0] += 1
            raise ValueError("nope")

        with pytest.raises(ValueError):
            always_fail()
        assert call_count[0] == 3

    @pytest.mark.parametrize("max_attempts", [1, 2, 4])
    def test_call_count_matches_max_attempts(self, monkeypatch, max_attempts: int) -> None:
        from app.retry import retry

        call_count = [0]
        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry(exceptions=(RuntimeError,), max_attempts=max_attempts)
        def fail() -> None:
            call_count[0] += 1
            raise RuntimeError("always fails")

        with pytest.raises(RuntimeError):
            fail()
        assert call_count[0] == max_attempts


class TestRetrySucceedsEventually:
    def test_succeeds_after_one_failure(self, monkeypatch) -> None:
        from app.retry import retry

        attempts = [0]
        monkeypatch.setattr("time.sleep", lambda _: None)

        @retry(exceptions=(OSError,), max_attempts=3)
        def fail_once() -> None:
            attempts[0] += 1
            if attempts[0] < 2:
                raise OSError("temporary")
            return "success"

        result = fail_once()
        assert result == "success"
        assert attempts[0] == 2


@pytest.mark.parametrize("max_retries", [0, 1, 2])
def test_retry_zero_or_few_attempts(max_retries: int, monkeypatch) -> None:
    """retry with max_attempts=1 never retries; higher values retry up to that count."""
    monkeypatch.setattr("time.sleep", lambda _: None)
    calls = [0]

    @retry(exceptions=(_Boom,), max_attempts=max(max_retries, 1), base_delay=0)
    def always_fail() -> None:
        calls[0] += 1
        raise _Boom("fail")

    with pytest.raises(_Boom):
        always_fail()
    assert calls[0] == max(max_retries, 1)


@pytest.mark.parametrize(
    "backoff,base,expected_min_second_sleep",
    [
        (2.0, 1.0, 2.0),
        (3.0, 1.0, 3.0),
        (1.5, 2.0, 3.0),
    ],
)
def test_retry_exponential_backoff_values(
    backoff: float, base: float, expected_min_second_sleep: float, monkeypatch
) -> None:
    """Delay grows by backoff factor between attempts."""
    sleeps: list[float] = []
    monkeypatch.setattr("app.retry.time.sleep", sleeps.append)

    @retry(exceptions=(_Boom,), max_attempts=3, base_delay=base, backoff=backoff, jitter=0.0)
    def always_fail() -> None:
        raise _Boom("fail")

    with pytest.raises(_Boom):
        always_fail()
    # Second sleep should be at least backoff * base
    assert len(sleeps) == 2
    assert sleeps[1] >= expected_min_second_sleep - 0.01


class TestWithRetryHelper:
    def test_with_retry_success(self, monkeypatch) -> None:
        from app.retry import with_retry

        monkeypatch.setattr("time.sleep", lambda _: None)
        result = with_retry(lambda: 42)
        assert result == 42

    def test_with_retry_retries_on_failure(self, monkeypatch) -> None:
        from app.retry import with_retry

        monkeypatch.setattr("time.sleep", lambda _: None)
        calls = [0]

        def flaky():
            calls[0] += 1
            if calls[0] < 2:
                raise ValueError("temporary")
            return "ok"

        result = with_retry(flaky, max_attempts=3)
        assert result == "ok"
        assert calls[0] == 2

    def test_with_retry_exhausted_raises(self, monkeypatch) -> None:
        from app.retry import with_retry

        monkeypatch.setattr("time.sleep", lambda _: None)
        with pytest.raises(RuntimeError):
            with_retry(lambda: (_ for _ in ()).throw(RuntimeError("boom")), max_attempts=2)


class TestRetryOnNetworkErrorExt:
    def test_returns_callable_decorator(self) -> None:
        from app.retry import retry_on_network_error

        decorator = retry_on_network_error(max_attempts=2)
        assert callable(decorator)

    def test_decorated_function_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.retry import retry_on_network_error

        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)

        @retry_on_network_error(max_attempts=3)
        def succeed() -> str:
            return "done"

        assert succeed() == "done"

    def test_raises_after_exhaustion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.retry import retry_on_network_error

        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)

        @retry_on_network_error(max_attempts=2)
        def always_fail() -> None:
            raise ConnectionError("network down")

        with pytest.raises(ConnectionError):
            always_fail()

    @pytest.mark.parametrize("max_attempts", [1, 2, 3])
    def test_call_count_bounded_by_max_attempts(
        self, max_attempts: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.retry import retry_on_network_error

        monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
        calls = [0]

        @retry_on_network_error(max_attempts=max_attempts)
        def counter() -> None:
            calls[0] += 1
            raise ConnectionError("boom")

        with pytest.raises(ConnectionError):
            counter()
        assert calls[0] == max_attempts


@pytest.mark.parametrize(
    "max_attempts,n_failures,should_succeed",
    [
        (3, 2, True),  # succeeds on 3rd attempt
        (3, 3, False),  # exhausts all attempts
        (1, 0, True),  # succeeds first time
        (5, 4, True),  # succeeds on 5th attempt
    ],
)
def test_retry_eventual_success(
    max_attempts: int, n_failures: int, should_succeed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.retry import retry

    monkeypatch.setattr("app.retry.time.sleep", lambda _: None)
    calls = [0]

    @retry(exceptions=(ValueError,), max_attempts=max_attempts, base_delay=0.0)
    def flaky() -> str:
        calls[0] += 1
        if calls[0] <= n_failures:
            raise ValueError("temporary")
        return "ok"

    if should_succeed:
        result = flaky()
        assert result == "ok"
    else:
        with pytest.raises(ValueError):
            flaky()


@pytest.mark.parametrize("delay", [0.0, 0.001])
def test_retry_respects_max_attempts_with_delay(delay: float) -> None:
    """retry gives up after max_attempts regardless of base_delay."""
    from app.retry import retry

    calls = [0]

    @retry(exceptions=(RuntimeError,), max_attempts=3, base_delay=delay)
    def always_fails() -> None:
        calls[0] += 1
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        always_fails()
    assert calls[0] == 3


def test_retry_does_not_suppress_unregistered_exception() -> None:
    """retry only catches listed exception types."""
    from app.retry import retry

    @retry(exceptions=(ValueError,), max_attempts=3, base_delay=0.0)
    def wrong_error() -> None:
        raise TypeError("not in the list")

    with pytest.raises(TypeError):
        wrong_error()


def test_retry_with_fallback_returns_fallback_on_failure() -> None:
    """retry_with_fallback returns the fallback value when all attempts fail."""
    from app.retry import retry_with_fallback

    calls = [0]

    def always_fails() -> int:
        calls[0] += 1
        raise RuntimeError("boom")

    result = retry_with_fallback(always_fails, fallback=-1, max_attempts=2)
    assert result == -1
    assert calls[0] == 2


def test_retry_with_fallback_returns_result_on_success() -> None:
    """retry_with_fallback returns the function's result when it succeeds."""
    from app.retry import retry_with_fallback

    def succeeds() -> str:
        return "ok"

    result = retry_with_fallback(succeeds, fallback="fallback")
    assert result == "ok"


def test_is_transient_classifies_connection_error() -> None:
    """is_transient returns True for ConnectionError."""
    from app.retry import is_transient

    assert is_transient(ConnectionError("refused")) is True


def test_is_transient_returns_false_for_value_error() -> None:
    """is_transient returns False for ValueError."""
    from app.retry import is_transient

    assert is_transient(ValueError("bad value")) is False


class TestRetryCount:
    def test_success_first_attempt_returns_one(self) -> None:
        from app.retry import retry_count

        result, attempts = retry_count(lambda: 42)
        assert result == 42
        assert attempts == 1

    def test_fails_once_then_succeeds(self) -> None:
        from app.retry import retry_count

        call_count = [0]

        def flaky():
            call_count[0] += 1
            if call_count[0] < 2:
                raise ValueError("boom")
            return "ok"

        result, attempts = retry_count(flaky, exceptions=(ValueError,), max_attempts=3)
        assert result == "ok"
        assert attempts == 2

    def test_all_fail_raises(self) -> None:
        from app.retry import retry_count

        with pytest.raises(ValueError):
            retry_count(
                lambda: (_ for _ in ()).throw(ValueError("x")),
                exceptions=(ValueError,),
                max_attempts=2,
            )

    def test_attempts_matches_actual_calls(self) -> None:
        from app.retry import retry_count

        _, attempts = retry_count(lambda: "hi", max_attempts=5)
        assert attempts == 1
