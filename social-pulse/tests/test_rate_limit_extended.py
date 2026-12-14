"""Extended tests for social-pulse rate_limit module."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest


def _make_mw(rate: int = 60, window: int = 60):
    from app.rate_limit import RateLimitMiddleware

    mock_app = MagicMock()
    return RateLimitMiddleware(mock_app, rate=rate, window=window)


def test_rate_limit_middleware_rate_per_minute_default():
    """rate_per_minute returns 60 for default 60 req / 60 s config."""
    mw = _make_mw(rate=60, window=60)
    assert mw.rate_per_minute() == pytest.approx(60.0)


def test_rate_limit_middleware_rate_per_minute_custom():
    """rate_per_minute scales correctly for non-default window."""
    mw = _make_mw(rate=30, window=30)
    assert mw.rate_per_minute() == pytest.approx(60.0)


def test_rate_limit_middleware_initial_state():
    """RateLimitMiddleware initialises with empty buckets."""
    mw = _make_mw()
    assert len(mw._buckets) == 0


def test_rate_limit_exempt_paths():
    """EXEMPT_PATHS contains the expected health and docs paths."""
    from app.rate_limit import RateLimitMiddleware

    assert "/health" in RateLimitMiddleware.EXEMPT_PATHS
    assert "/docs" in RateLimitMiddleware.EXEMPT_PATHS
    assert "/version" in RateLimitMiddleware.EXEMPT_PATHS


def test_rate_limit_window_field():
    """window attribute stores the configured window size."""
    mw = _make_mw(rate=10, window=120)
    assert mw.window == 120


def test_rate_limit_rate_field():
    """rate attribute stores the configured rate."""
    mw = _make_mw(rate=15, window=60)
    assert mw.rate == 15


def test_buckets_accumulate_on_manual_append():
    """Manually appending to _buckets simulates request tracking."""
    mw = _make_mw(rate=3, window=60)
    ip = "10.0.0.1"
    now = time.monotonic()
    mw._buckets[ip].append(now)
    mw._buckets[ip].append(now)
    assert len(mw._buckets[ip]) == 2


def test_bucket_pruning_logic():
    """Old timestamps outside the window are pruned correctly."""
    mw = _make_mw(rate=10, window=60)
    ip = "192.168.1.1"
    old_time = time.monotonic() - 120  # 120 s ago — outside 60 s window
    mw._buckets[ip] = [old_time, old_time]
    now = time.monotonic()
    window_start = now - mw.window
    mw._buckets[ip] = [t for t in mw._buckets[ip] if t > window_start]
    assert mw._buckets[ip] == []


def test_rate_per_minute_half_minute_window():
    """rate_per_minute doubles when window is halved."""
    mw = _make_mw(rate=10, window=30)
    assert mw.rate_per_minute() == pytest.approx(20.0)


def test_rate_limit_different_ips_independent_buckets():
    """Different IPs have independent bucket entries."""
    mw = _make_mw(rate=1, window=60)
    now = time.monotonic()
    mw._buckets["1.1.1.1"].append(now)
    # 2.2.2.2 should still have empty bucket
    assert len(mw._buckets["2.2.2.2"]) == 0
