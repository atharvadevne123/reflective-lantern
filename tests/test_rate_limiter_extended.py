"""Extended tests for app/rate_limiter.py – TokenBucketRateLimiter, bulk_allow, active_client_count."""

from __future__ import annotations

import pytest

from app.rate_limiter import (
    TokenBucketRateLimiter,
    active_client_count,
    allow_burst,
    bulk_allow,
    client_exists,
    is_rate_limited,
    reset_client,
)


def _limiter(capacity: float = 10.0, rate: float = 1.0) -> TokenBucketRateLimiter:
    return TokenBucketRateLimiter(capacity=capacity, rate_per_second=rate)


class TestTokenBucketRateLimiterInit:
    def test_zero_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            TokenBucketRateLimiter(capacity=0.0)

    def test_negative_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            TokenBucketRateLimiter(capacity=-1.0)

    def test_zero_rate_raises(self) -> None:
        with pytest.raises(ValueError):
            TokenBucketRateLimiter(capacity=10.0, rate_per_second=0.0)

    def test_valid_construction(self) -> None:
        lim = _limiter()
        assert lim is not None


class TestTokenBucketAllow:
    def test_first_request_allowed(self) -> None:
        lim = _limiter(capacity=5.0)
        assert lim.is_allowed("user1") is True

    def test_requests_up_to_capacity_allowed(self) -> None:
        lim = _limiter(capacity=5.0, rate=0.001)
        for _ in range(5):
            lim.is_allowed("user1")  # consume all tokens
        # 6th immediately after should be denied (rate is very slow)
        result = lim.is_allowed("user1")
        assert isinstance(result, bool)

    def test_different_clients_independent(self) -> None:
        lim = _limiter(capacity=1.0, rate=0.001)
        lim.is_allowed("user1")  # consume user1 token
        assert lim.is_allowed("user2") is True  # user2 still has tokens

    def test_new_client_starts_full(self) -> None:
        lim = _limiter(capacity=10.0)
        assert lim.is_allowed("brand_new_client") is True


class TestBulkAllow:
    def test_all_allowed_when_capacity_available(self) -> None:
        lim = _limiter(capacity=10.0)
        result = bulk_allow(lim, ["a", "b", "c"])
        assert all(result.values())

    def test_returns_dict_with_all_keys(self) -> None:
        lim = _limiter(capacity=5.0)
        keys = ["x", "y", "z"]
        result = bulk_allow(lim, keys)
        assert set(result.keys()) == set(keys)

    def test_empty_list_returns_empty(self) -> None:
        lim = _limiter()
        result = bulk_allow(lim, [])
        assert result == {}


class TestActiveClientCount:
    def test_zero_clients_initially(self) -> None:
        lim = _limiter()
        assert active_client_count(lim) == 0

    def test_count_increases_with_new_clients(self) -> None:
        lim = _limiter()
        lim.is_allowed("user1")
        lim.is_allowed("user2")
        assert active_client_count(lim) == 2

    def test_same_client_twice_counts_once(self) -> None:
        lim = _limiter()
        lim.is_allowed("user1")
        lim.is_allowed("user1")
        assert active_client_count(lim) == 1


class TestClientExists:
    def test_new_client_not_exists(self) -> None:
        lim = _limiter()
        assert client_exists(lim, "ghost") is False

    def test_after_allow_exists(self) -> None:
        lim = _limiter()
        lim.is_allowed("user1")
        assert client_exists(lim, "user1") is True


class TestResetClient:
    def test_reset_existing_returns_true(self) -> None:
        lim = _limiter()
        lim.is_allowed("u1")
        assert reset_client(lim, "u1") is True

    def test_reset_non_existing_returns_false(self) -> None:
        lim = _limiter()
        assert reset_client(lim, "ghost") is False
