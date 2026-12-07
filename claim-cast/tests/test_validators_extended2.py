"""Tests for severity_ratio() in claim-cast validators."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.validators import severity_ratio


class TestSeverityRatio:
    def test_half_policy_limit(self) -> None:
        assert severity_ratio(5000.0, 10000.0) == pytest.approx(0.5)

    def test_full_claim_capped_at_one(self) -> None:
        assert severity_ratio(15000.0, 10000.0) == pytest.approx(1.0)

    def test_zero_claim(self) -> None:
        assert severity_ratio(0.0, 10000.0) == pytest.approx(0.0)

    def test_zero_policy_limit_returns_zero(self) -> None:
        assert severity_ratio(5000.0, 0.0) == 0.0

    def test_negative_policy_limit_returns_zero(self) -> None:
        assert severity_ratio(5000.0, -1.0) == 0.0
