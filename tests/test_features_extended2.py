"""Extended tests for utility functions in app.features."""

from __future__ import annotations

import pytest

from app.features import (
    bin_feature,
    clip_feature_values,
    cumulative_sum_feature,
    difference_feature,
    encode_cyclical,
    lag_features,
    minmax_normalize,
    normalize_consumption,
    percentile_feature,
    rank_features,
    ratio_feature,
    rolling_max_feature,
    top_k_features,
    zscore_feature,
)


class TestEncyclical:
    def test_zero_maps_to_one_zero(self) -> None:
        sin_v, cos_v = encode_cyclical(0.0, 24.0)
        assert sin_v == pytest.approx(0.0, abs=1e-9)
        assert cos_v == pytest.approx(1.0, abs=1e-9)

    def test_half_cycle_maps_to_minus_one(self) -> None:
        _, cos_v = encode_cyclical(12.0, 24.0)
        assert cos_v == pytest.approx(-1.0, abs=1e-9)

    def test_values_in_unit_circle(self) -> None:
        for h in range(24):
            s, c = encode_cyclical(float(h), 24.0)
            assert s**2 + c**2 == pytest.approx(1.0, abs=1e-9)


class TestZscoreFeature:
    def test_uniform_returns_zeros(self) -> None:
        result = zscore_feature([5.0, 5.0, 5.0])
        for v in result:
            assert v == pytest.approx(0.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            zscore_feature([])

    def test_known_values(self) -> None:
        result = zscore_feature([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
        assert len(result) == 8


class TestMinmaxNormalize:
    def test_range_is_zero_to_one(self) -> None:
        result = minmax_normalize([0.0, 5.0, 10.0])
        assert min(result) == pytest.approx(0.0)
        assert max(result) == pytest.approx(1.0)

    def test_constant_returns_zeros(self) -> None:
        result = minmax_normalize([3.0, 3.0, 3.0])
        for v in result:
            assert v == pytest.approx(0.0)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            minmax_normalize([])


class TestNormalizeConsumption:
    def test_minmax_method(self) -> None:
        result = normalize_consumption([1.0, 2.0, 3.0], method="minmax")
        assert result[0] == pytest.approx(0.0)
        assert result[-1] == pytest.approx(1.0)

    def test_zscore_method(self) -> None:
        result = normalize_consumption([2.0, 2.0, 2.0], method="zscore")
        for v in result:
            assert v == pytest.approx(0.0)

    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError):
            normalize_consumption([1.0, 2.0], method="bogus")


class TestClipFeatureValues:
    def test_clips_above_high(self) -> None:
        assert clip_feature_values([10.0, 100.0], 0.0, 50.0) == [10.0, 50.0]

    def test_clips_below_low(self) -> None:
        assert clip_feature_values([-5.0, 5.0], 0.0, 10.0) == [0.0, 5.0]

    def test_no_change_within_range(self) -> None:
        vals = [1.0, 2.0, 3.0]
        assert clip_feature_values(vals, 0.0, 10.0) == vals


class TestLagFeatures:
    def test_lag_1_creates_key(self) -> None:
        result = lag_features([1.0, 2.0, 3.0], [1])
        assert "lag_1" in result

    def test_lag_1_first_element_is_none(self) -> None:
        result = lag_features([10.0, 20.0, 30.0], [1])
        assert result["lag_1"][0] is None

    def test_lag_1_second_element_is_first_value(self) -> None:
        result = lag_features([10.0, 20.0, 30.0], [1])
        assert result["lag_1"][1] == pytest.approx(10.0)


class TestRatioFeature:
    def test_simple_ratio(self) -> None:
        assert ratio_feature([10.0], [2.0]) == [pytest.approx(5.0)]

    def test_zero_denominator_raises(self) -> None:
        with pytest.raises(ValueError):
            ratio_feature([1.0], [0.0])


class TestBinFeature:
    def test_first_bin(self) -> None:
        assert bin_feature([0.5], [1.0, 2.0, 3.0])[0] == 0

    def test_last_bin(self) -> None:
        assert bin_feature([5.0], [1.0, 2.0, 3.0])[0] == 3


class TestRollingMax:
    def test_window_1_is_identity(self) -> None:
        vals = [3.0, 1.0, 4.0]
        assert rolling_max_feature(vals, window=1) == vals

    def test_window_3(self) -> None:
        result = rolling_max_feature([1.0, 2.0, 3.0, 2.0], window=3)
        assert result[2] == pytest.approx(3.0)


class TestDifferenceFeature:
    def test_first_order(self) -> None:
        result = difference_feature([1.0, 3.0, 6.0], order=1)
        assert result == pytest.approx([2.0, 3.0])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            difference_feature([], order=1)


class TestCumulativeSum:
    def test_known_values(self) -> None:
        assert cumulative_sum_feature([1.0, 2.0, 3.0]) == pytest.approx([1.0, 3.0, 6.0])


class TestRankFeatures:
    def test_sorted_descending(self) -> None:
        result = rank_features({"a": 0.5, "b": 1.0, "c": 0.1})
        names = [r[0] for r in result]
        assert names[0] == "b"

    def test_top_k(self) -> None:
        result = top_k_features({"a": 0.5, "b": 1.0, "c": 0.1}, k=2)
        assert result == ["b", "a"]


class TestPercentileFeature:
    @pytest.mark.parametrize(
        "values,p,expected",
        [
            ([0.0, 50.0, 100.0], 50, 50.0),
            ([1.0, 2.0, 3.0, 4.0], 100, 4.0),
        ],
    )
    def test_percentile(
        self, values: list[float], p: int, expected: float
    ) -> None:
        assert percentile_feature(values, p) == pytest.approx(expected)
