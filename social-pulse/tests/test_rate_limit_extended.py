"""Extended tests for social-pulse rate_limit module."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest


def test_rate_limit_middleware_rate_per_minute_default():
    """RateLimitMiddleware.rate_per_minute returns 60 for default config."""
    from unittest.mock import MagicMock

    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=60, window=60)
    assert mw.rate_per_minute() == pytest.approx(60.0)


def test_rate_limit_middleware_rate_per_minute_custom():
    """rate_per_minute scales correctly for non-default window."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=30, window=30)
    assert mw.rate_per_minute() == pytest.approx(60.0)


def test_rate_limit_middleware_initial_state():
    """RateLimitMiddleware initialises with empty buckets."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app)
    assert len(mw._buckets) == 0


def test_rate_limit_exempt_paths():
    """EXEMPT_PATHS contains the expected health and docs paths."""
    from app.rate_limit import RateLimitMiddleware

    assert "/health" in RateLimitMiddleware.EXEMPT_PATHS
    assert "/docs" in RateLimitMiddleware.EXEMPT_PATHS
    assert "/version" in RateLimitMiddleware.EXEMPT_PATHS


def test_rate_limit_middleware_allows_first_request():
    """is_allowed returns True for the first request from an IP."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=5, window=60)
    assert mw.is_allowed("192.168.1.1") is True


def test_rate_limit_middleware_blocks_after_limit():
    """is_allowed returns False after rate requests within window."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=3, window=60)
    ip = "10.0.0.1"
    for _ in range(3):
        assert mw.is_allowed(ip) is True
    assert mw.is_allowed(ip) is False


def test_rate_limit_middleware_window_expiry():
    """is_allowed resets after the window expires."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=1, window=1)
    ip = "10.0.0.2"
    assert mw.is_allowed(ip) is True
    assert mw.is_allowed(ip) is False
    # Manually expire the bucket
    mw._buckets[ip] = []
    assert mw.is_allowed(ip) is True


def test_rate_limit_different_ips_independent():
    """Rate limiting is per-IP; different IPs have independent counters."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=1, window=60)
    assert mw.is_allowed("1.1.1.1") is True
    assert mw.is_allowed("2.2.2.2") is True
    assert mw.is_allowed("1.1.1.1") is False
    assert mw.is_allowed("2.2.2.2") is False


def test_rate_limit_middleware_reset_ip():
    """reset_ip clears the bucket for a specific IP."""
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    mw = RateLimitMiddleware(mock_app, rate=1, window=60)
    ip = "172.16.0.1"
    mw.is_allowed(ip)
    mw.is_allowed(ip)  # now blocked
    mw.reset_ip(ip)
    assert mw.is_allowed(ip) is True
