"""Second extended batch of tests for Cyber-Guard rate-limit utilities."""

from __future__ import annotations

from collections import deque

import pytest

from app.rate_limit import (
    WINDOW_SECONDS,
    _client_key,
    _prune,
    reset_rate_limit_state,
)


@pytest.fixture(autouse=True)
def clean_state():
    reset_rate_limit_state()
    yield
    reset_rate_limit_state()


class TestPrune:
    def test_removes_old_timestamps(self):
        bucket = deque([0.0, 1.0, 2.0])
        _prune(bucket, 1000.0)
        assert len(bucket) == 0

    def test_keeps_recent_timestamps(self):
        import time

        now = time.time()
        bucket = deque([now - 10, now - 5, now])
        _prune(bucket, now)
        assert len(bucket) == 3

    def test_mixed_timestamps(self):
        import time

        now = time.time()
        bucket = deque([0.0, now - 10])
        _prune(bucket, now)
        assert len(bucket) == 1

    def test_empty_bucket_no_error(self):
        bucket = deque()
        _prune(bucket, 1000.0)
        assert len(bucket) == 0

    def test_window_boundary(self):
        import time

        now = time.time()
        cutoff = now - WINDOW_SECONDS
        bucket = deque([cutoff - 1, cutoff, cutoff + 1])
        _prune(bucket, now)
        assert len(bucket) == 1


class TestClientKey:
    def test_forwarded_for_first_hop(self):
        class FakeRequest:
            class Headers:
                @staticmethod
                def get(name, default=None):
                    if name == "X-Forwarded-For":
                        return "10.0.0.1, 192.168.1.1"
                    return default

            headers = Headers
            client = None

        req = FakeRequest()
        assert _client_key(req) == "10.0.0.1"

    def test_no_forwarded_uses_client(self):
        class FakeRequest:
            class Headers:
                @staticmethod
                def get(name, default=None):
                    return default

            headers = Headers

            class Client:
                host = "1.2.3.4"

            client = Client

        req = FakeRequest()
        assert _client_key(req) == "1.2.3.4"

    def test_no_client_returns_unknown(self):
        class FakeRequest:
            class Headers:
                @staticmethod
                def get(name, default=None):
                    return default

            headers = Headers
            client = None

        req = FakeRequest()
        assert _client_key(req) == "unknown"

    def test_forwarded_stripped(self):
        class FakeRequest:
            class Headers:
                @staticmethod
                def get(name, default=None):
                    if name == "X-Forwarded-For":
                        return "  192.168.0.1  , 10.0.0.1"
                    return default

            headers = Headers
            client = None

        req = FakeRequest()
        assert _client_key(req) == "192.168.0.1"


class TestWindowSeconds:
    def test_window_is_60(self):
        assert WINDOW_SECONDS == 60

    def test_window_is_int(self):
        assert isinstance(WINDOW_SECONDS, int)


class TestResetRateLimitState:
    def test_reset_clears_all(self):
        import time

        from app.rate_limit import _HITS

        _HITS["some-ip"].append(time.time())
        reset_rate_limit_state()
        assert len(_HITS) == 0

    def test_reset_idempotent(self):
        reset_rate_limit_state()
        reset_rate_limit_state()
        from app.rate_limit import _HITS

        assert len(_HITS) == 0
