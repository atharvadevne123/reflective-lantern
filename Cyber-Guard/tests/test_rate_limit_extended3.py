"""Tests for get_hit_count() in Cyber-Guard rate_limit module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.rate_limit import _HITS, get_hit_count, reset_rate_limit_state


class TestGetHitCount:
    def setup_method(self) -> None:
        reset_rate_limit_state()

    def teardown_method(self) -> None:
        reset_rate_limit_state()

    def test_unknown_key_returns_zero(self) -> None:
        assert get_hit_count("192.168.0.1") == 0

    def test_hit_count_after_manual_insert(self) -> None:
        import time

        now = time.time()
        _HITS["10.0.0.1"].append(now)
        _HITS["10.0.0.1"].append(now)
        assert get_hit_count("10.0.0.1") == 2

    def test_reset_clears_count(self) -> None:
        import time

        _HITS["10.0.0.2"].append(time.time())
        reset_rate_limit_state()
        assert get_hit_count("10.0.0.2") == 0
