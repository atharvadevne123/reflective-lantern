"""Extended tests for net_demand_after_shaving in app.peak_shaving."""

from __future__ import annotations

import pytest

from app.peak_shaving import net_demand_after_shaving


class TestNetDemandAfterShaving:
    def test_values_above_threshold_clipped(self) -> None:
        result = net_demand_after_shaving([80.0, 100.0, 120.0], 100.0)
        assert result == [80.0, 100.0, 100.0]

    def test_all_below_threshold_unchanged(self) -> None:
        values = [10.0, 20.0, 30.0]
        result = net_demand_after_shaving(values, 50.0)
        assert result == values

    def test_zero_threshold_clips_all(self) -> None:
        result = net_demand_after_shaving([10.0, 20.0], 0.0)
        assert result == [0.0, 0.0]

    def test_empty_list_returns_empty(self) -> None:
        assert net_demand_after_shaving([], 100.0) == []

    def test_negative_threshold_raises(self) -> None:
        with pytest.raises(ValueError):
            net_demand_after_shaving([10.0], -1.0)

    def test_does_not_mutate_input(self) -> None:
        original = [50.0, 150.0]
        net_demand_after_shaving(original, 100.0)
        assert original == [50.0, 150.0]

    @pytest.mark.parametrize(
        "values,threshold,expected",
        [
            ([5.0, 10.0, 15.0], 10.0, [5.0, 10.0, 10.0]),
            ([100.0, 100.0], 100.0, [100.0, 100.0]),
            ([0.0, 50.0, 100.0], 75.0, [0.0, 50.0, 75.0]),
        ],
    )
    def test_parametrized(
        self, values: list[float], threshold: float, expected: list[float]
    ) -> None:
        assert net_demand_after_shaving(values, threshold) == expected
