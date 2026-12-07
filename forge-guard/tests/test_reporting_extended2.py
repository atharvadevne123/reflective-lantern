"""Extended tests for forge-guard reporting utilities."""

from __future__ import annotations

import pytest

from app.reporting import format_defect_rate_pct


class TestFormatDefectRatePct:
    def test_zero_rate(self):
        assert format_defect_rate_pct(0.0) == "0.00%"

    def test_full_rate(self):
        assert format_defect_rate_pct(1.0) == "100.00%"

    def test_half_rate(self):
        assert format_defect_rate_pct(0.5) == "50.00%"

    def test_small_rate(self):
        assert format_defect_rate_pct(0.1234) == "12.34%"

    def test_returns_string(self):
        result = format_defect_rate_pct(0.25)
        assert isinstance(result, str)

    def test_ends_with_percent(self):
        result = format_defect_rate_pct(0.75)
        assert result.endswith("%")

    def test_two_decimal_places(self):
        result = format_defect_rate_pct(0.33333)
        parts = result.rstrip("%").split(".")
        assert len(parts) == 2
        assert len(parts[1]) == 2

    @pytest.mark.parametrize(
        "rate,expected",
        [
            (0.0, "0.00%"),
            (0.1, "10.00%"),
            (0.25, "25.00%"),
            (0.5, "50.00%"),
            (0.75, "75.00%"),
            (1.0, "100.00%"),
        ],
    )
    def test_various_rates(self, rate, expected):
        assert format_defect_rate_pct(rate) == expected

    def test_small_fraction_precision(self):
        result = format_defect_rate_pct(0.001)
        assert result == "0.10%"

    def test_rate_above_one_works(self):
        result = format_defect_rate_pct(1.5)
        assert result == "150.00%"
