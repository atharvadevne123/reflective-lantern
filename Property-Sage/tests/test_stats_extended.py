"""Extended tests for Property-Sage neighbourhood statistics helpers."""

from __future__ import annotations

import pytest

from app.stats import (
    neighborhood_benchmark,
    neighborhood_price_stats,
    property_investment_score,
)


class TestNeighborhoodPriceStats:
    def test_empty_returns_zeros(self):
        result = neighborhood_price_stats([])
        assert result == {
            "mean": 0.0,
            "median": 0.0,
            "std_dev": 0.0,
            "min": 0.0,
            "max": 0.0,
            "count": 0,
        }

    def test_single_value(self):
        result = neighborhood_price_stats([500000.0])
        assert result["mean"] == pytest.approx(500000.0)
        assert result["min"] == pytest.approx(500000.0)
        assert result["max"] == pytest.approx(500000.0)
        assert result["std_dev"] == pytest.approx(0.0)
        assert result["count"] == 1

    def test_mean_calculation(self):
        result = neighborhood_price_stats([100.0, 200.0, 300.0])
        assert result["mean"] == pytest.approx(200.0)

    def test_median_calculation(self):
        result = neighborhood_price_stats([100.0, 200.0, 300.0])
        assert result["median"] == pytest.approx(200.0)

    def test_min_max(self):
        result = neighborhood_price_stats([300.0, 100.0, 200.0])
        assert result["min"] == pytest.approx(100.0)
        assert result["max"] == pytest.approx(300.0)

    def test_count(self):
        result = neighborhood_price_stats([1.0, 2.0, 3.0, 4.0, 5.0])
        assert result["count"] == 5

    def test_std_dev_nonzero_for_varying(self):
        result = neighborhood_price_stats([100.0, 200.0, 300.0])
        assert result["std_dev"] > 0

    def test_has_all_keys(self):
        result = neighborhood_price_stats([1.0, 2.0])
        assert set(result.keys()) == {"mean", "median", "std_dev", "min", "max", "count"}

    @pytest.mark.parametrize(
        "prices",
        [
            [100.0],
            [100.0, 200.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
    )
    def test_various_inputs(self, prices):
        result = neighborhood_price_stats(prices)
        assert result["count"] == len(prices)


class TestNeighborhoodBenchmark:
    def test_empty_population_returns_defaults(self):
        result = neighborhood_benchmark(500000.0, [])
        assert result["percentile_rank"] == 0.0
        assert result["above_median"] is False

    def test_above_all_gives_100th_percentile(self):
        result = neighborhood_benchmark(1000000.0, [100.0, 200.0, 300.0])
        assert result["percentile_rank"] == pytest.approx(100.0)

    def test_below_all_gives_0th_percentile(self):
        result = neighborhood_benchmark(0.0, [100.0, 200.0, 300.0])
        assert result["percentile_rank"] == pytest.approx(0.0)

    def test_above_median_flag(self):
        result = neighborhood_benchmark(300.0, [100.0, 200.0, 400.0])
        assert result["above_median"] is True

    def test_below_median_flag(self):
        result = neighborhood_benchmark(50.0, [100.0, 200.0, 300.0])
        assert result["above_median"] is False

    def test_delta_from_mean_positive(self):
        result = neighborhood_benchmark(300.0, [100.0, 200.0, 300.0])
        assert result["delta_from_mean"] > 0

    def test_delta_from_mean_negative(self):
        result = neighborhood_benchmark(100.0, [200.0, 300.0, 400.0])
        assert result["delta_from_mean"] < 0

    def test_has_expected_keys(self):
        result = neighborhood_benchmark(100.0, [100.0, 200.0])
        assert set(result.keys()) == {"percentile_rank", "delta_from_mean", "above_median"}


class TestPropertyInvestmentScore:
    def test_returns_float(self):
        result = property_investment_score(0.05, 300.0, 300.0, 0.06)
        assert isinstance(result, float)

    def test_in_range_0_10(self):
        result = property_investment_score(0.05, 300.0, 300.0, 0.06)
        assert 0.0 <= result <= 10.0

    def test_zero_market_price_no_error(self):
        result = property_investment_score(0.05, 300.0, 0.0, 0.06)
        assert 0.0 <= result <= 10.0

    def test_higher_cap_rate_better_score(self):
        low_cap = property_investment_score(0.03, 300.0, 300.0, 0.06)
        high_cap = property_investment_score(0.08, 300.0, 300.0, 0.06)
        assert high_cap > low_cap

    def test_lower_price_vs_market_better_score(self):
        below_market = property_investment_score(0.05, 200.0, 300.0, 0.06)
        above_market = property_investment_score(0.05, 400.0, 300.0, 0.06)
        assert below_market > above_market

    @pytest.mark.parametrize(
        "cap,sqft,market,yield_",
        [
            (0.05, 300.0, 300.0, 0.06),
            (0.08, 200.0, 300.0, 0.08),
            (0.03, 400.0, 300.0, 0.04),
        ],
    )
    def test_various_inputs_in_range(self, cap, sqft, market, yield_):
        result = property_investment_score(cap, sqft, market, yield_)
        assert 0.0 <= result <= 10.0
