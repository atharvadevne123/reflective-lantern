"""Extended tests for forge-guard app/reporting.py — format_defect_rate_pct."""

from __future__ import annotations

import pytest

from app.reporting import format_defect_rate_pct


class TestFormatDefectRatePct:
    def test_zero_rate(self) -> None:
        assert format_defect_rate_pct(0.0) == "0.00%"

    def test_one_rate(self) -> None:
        assert format_defect_rate_pct(1.0) == "100.00%"

    def test_half_rate(self) -> None:
        assert format_defect_rate_pct(0.5) == "50.00%"

    def test_small_rate(self) -> None:
        assert format_defect_rate_pct(0.001) == "0.10%"

    def test_returns_string(self) -> None:
        assert isinstance(format_defect_rate_pct(0.3), str)

    def test_ends_with_percent(self) -> None:
        assert format_defect_rate_pct(0.25).endswith("%")

    def test_two_decimal_places(self) -> None:
        result = format_defect_rate_pct(0.1234)
        decimal_part = result.rstrip("%").split(".")[-1]
        assert len(decimal_part) == 2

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
    def test_parametrised_formatting(self, rate: float, expected: str) -> None:
        assert format_defect_rate_pct(rate) == expected
