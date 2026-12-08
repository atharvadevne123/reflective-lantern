"""Extended tests for benchmark_percentile_band in app.energy_benchmark."""

from __future__ import annotations

import pytest

from app.energy_benchmark import benchmark_percentile_band


class TestBenchmarkPercentileBand:
    def test_100_is_top_quartile(self) -> None:
        assert benchmark_percentile_band(100.0) == "top_quartile"

    def test_75_is_top_quartile(self) -> None:
        assert benchmark_percentile_band(75.0) == "top_quartile"

    def test_74_is_above_median(self) -> None:
        assert benchmark_percentile_band(74.0) == "above_median"

    def test_50_is_above_median(self) -> None:
        assert benchmark_percentile_band(50.0) == "above_median"

    def test_49_is_below_median(self) -> None:
        assert benchmark_percentile_band(49.0) == "below_median"

    def test_25_is_below_median(self) -> None:
        assert benchmark_percentile_band(25.0) == "below_median"

    def test_24_is_bottom_quartile(self) -> None:
        assert benchmark_percentile_band(24.0) == "bottom_quartile"

    def test_0_is_bottom_quartile(self) -> None:
        assert benchmark_percentile_band(0.0) == "bottom_quartile"

    def test_above_100_raises(self) -> None:
        with pytest.raises(ValueError):
            benchmark_percentile_band(101.0)

    def test_below_0_raises(self) -> None:
        with pytest.raises(ValueError):
            benchmark_percentile_band(-1.0)

    @pytest.mark.parametrize(
        "pct,expected",
        [
            (80.0, "top_quartile"),
            (55.0, "above_median"),
            (35.0, "below_median"),
            (10.0, "bottom_quartile"),
        ],
    )
    def test_parametrized(self, pct: float, expected: str) -> None:
        assert benchmark_percentile_band(pct) == expected
