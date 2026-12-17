"""Extended tests for middleware module."""

from __future__ import annotations

from app.middleware import (
    WINDOW_SECONDS,
    RateLimitMiddleware,
    reset_rate_limiter,
)


def test_window_seconds_value() -> None:
    assert WINDOW_SECONDS == 60.0


def test_reset_rate_limiter() -> None:
    reset_rate_limiter()


def test_rate_limit_middleware_init() -> None:
    async def dummy_app(scope, receive, send):  # noqa: ANN001
        pass

    mw = RateLimitMiddleware(dummy_app, limit=100)
    assert mw.limit == 100


def test_rate_limit_middleware_default_limit() -> None:
    async def dummy_app(scope, receive, send):  # noqa: ANN001
        pass

    mw = RateLimitMiddleware(dummy_app)
    assert mw.limit == 120


def test_reset_clears_state() -> None:
    import app.middleware as mw_module

    mw_module._requests["test_ip"] = __import__("collections").deque([1.0, 2.0])
    reset_rate_limiter()
    assert len(mw_module._requests) == 0


def test_multiple_resets_idempotent() -> None:
    reset_rate_limiter()
    reset_rate_limiter()
    import app.middleware as mw_module

    assert len(mw_module._requests) == 0
