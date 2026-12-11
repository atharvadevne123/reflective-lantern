"""Extended tests for Property-Sage app/stats.py (batch 2)."""

from __future__ import annotations

import pytest

from app.stats import (
    neighborhood_benchmark,
    neighborhood_price_stats,
    property_investment_score,
)


class TestNeighborhoodPriceStats:
    def test_empty_list_returns_zeros(self) -> None:
        result = neighborhood_price_stats([])
        assert result["count"] == 0
        assert result["mean"] == 0.0
        assert result["median"] == 0.0

    def test_single_value_no_std_dev(self) -> None:
        result = neighborhood_price_stats([100_000.0])
        assert result["count"] == 1
        assert result["std_dev"] == 0.0
        assert result["mean"] == pytest.approx(100_000.0)

    def test_all_expected_keys(self) -> None:
        result = neighborhood_price_stats([100.0, 200.0])
        for key in ("mean", "median", "std_dev", "min", "max", "count"):
            assert key in result

    def test_min_max_correct(self) -> None:
        prices = [300.0, 100.0, 200.0]
        result = neighborhood_price_stats(prices)
        assert result["min"] == pytest.approx(100.0)
        assert result["max"] == pytest.approx(300.0)

    def test_mean_correct(self) -> None:
        prices = [100.0, 200.0, 300.0]
        result = neighborhood_price_stats(prices)
        assert result["mean"] == pytest.approx(200.0)

    def test_median_correct_odd(self) -> None:
        prices = [100.0, 300.0, 200.0]
        result = neighborhood_price_stats(prices)
        assert result["median"] == pytest.approx(200.0)

    def test_count_correct(self) -> None:
        prices = [100.0, 200.0, 300.0, 400.0]
        result = neighborhood_price_stats(prices)
        assert result["count"] == 4

    def test_std_dev_non_negative(self) -> None:
        prices = [100.0, 150.0, 200.0, 250.0]
        result = neighborhood_price_stats(prices)
        assert result["std_dev"] >= 0.0

    @pytest.mark.parametrize(
        "prices,expected_mean",
        [
            ([100.0], 100.0),
            ([0.0, 100.0], 50.0),
            ([50.0, 50.0, 50.0], 50.0),
        ],
    )
    def test_parametrised_means(self, prices: list, expected_mean: float) -> None:
        assert neighborhood_price_stats(prices)["mean"] == pytest.approx(expected_mean)


class TestNeighborhoodBenchmark:
    def test_empty_neighborhood_returns_defaults(self) -> None:
        result = neighborhood_benchmark(500_000.0, [])
        assert result["percentile_rank"] == 0.0
        assert result["above_median"] is False

    def test_has_all_keys(self) -> None:
        result = neighborhood_benchmark(200.0, [100.0, 200.0, 300.0])
        for key in ("percentile_rank", "delta_from_mean", "above_median"):
            assert key in result

    def test_highest_price_percentile_high(self) -> None:
        prices = [100.0, 200.0, 300.0]
        result = neighborhood_benchmark(400.0, prices)
        assert result["percentile_rank"] == pytest.approx(100.0)

    def test_lowest_price_percentile_zero(self) -> None:
        prices = [200.0, 300.0, 400.0]
        result = neighborhood_benchmark(100.0, prices)
        assert result["percentile_rank"] == pytest.approx(0.0)

    def test_above_mean(self) -> None:
        prices = [100.0, 100.0, 100.0]
        result = neighborhood_benchmark(200.0, prices)
        assert result["delta_from_mean"] == pytest.approx(100.0)

    def test_above_median_flag(self) -> None:
        prices = [100.0, 200.0, 300.0]
        result = neighborhood_benchmark(250.0, prices)
        assert result["above_median"] is True

    def test_below_median_flag(self) -> None:
        prices = [100.0, 200.0, 300.0]
        result = neighborhood_benchmark(150.0, prices)
        assert result["above_median"] is False


class TestPropertyInvestmentScore:
    def test_score_in_range(self) -> None:
        score = property_investment_score(0.08, 200.0, 200.0, 0.07)
        assert 0.0 <= score <= 10.0

    def test_zero_market_avg_uses_midpoint_value_score(self) -> None:
        score = property_investment_score(0.08, 200.0, 0.0, 0.07)
        assert 0.0 <= score <= 10.0

    def test_low_price_vs_market_scores_higher(self) -> None:
        below_market = property_investment_score(0.08, 100.0, 200.0, 0.07)
        above_market = property_investment_score(0.08, 300.0, 200.0, 0.07)
        assert below_market >= above_market

    def test_high_cap_rate_scores_higher(self) -> None:
        high_cap = property_investment_score(0.15, 200.0, 200.0, 0.07)
        low_cap = property_investment_score(0.03, 200.0, 200.0, 0.07)
        assert high_cap > low_cap

    @pytest.mark.parametrize(
        "cap,ppsqft,market,yld",
        [
            (0.0, 200.0, 200.0, 0.0),
            (0.10, 100.0, 200.0, 0.10),
            (0.05, 300.0, 200.0, 0.05),
        ],
    )
    def test_various_inputs_no_error(
        self, cap: float, ppsqft: float, market: float, yld: float
    ) -> None:
        score = property_investment_score(cap, ppsqft, market, yld)
        assert 0.0 <= score <= 10.0
