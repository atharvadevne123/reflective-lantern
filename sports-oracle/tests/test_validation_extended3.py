"""Tests for validate_range() in sports-oracle validation module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.validation import validate_range


class TestValidateRange:
    def test_value_in_range_returned(self) -> None:
        assert validate_range(5.0, "score", 0.0, 10.0) == 5.0

    def test_value_at_lower_bound(self) -> None:
        assert validate_range(0.0, "score", 0.0, 10.0) == 0.0

    def test_value_at_upper_bound(self) -> None:
        assert validate_range(10.0, "score", 0.0, 10.0) == 10.0

    def test_below_low_raises(self) -> None:
        with pytest.raises(ValueError, match="score"):
            validate_range(-1.0, "score", 0.0, 10.0)

    def test_above_high_raises(self) -> None:
        with pytest.raises(ValueError, match="score"):
            validate_range(11.0, "score", 0.0, 10.0)

    def test_returns_float(self) -> None:
        result = validate_range(3, "count", 0, 10)
        assert isinstance(result, float)
