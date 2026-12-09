"""Extended tests for load_duration_curve in app.load_profile."""

from __future__ import annotations

import pytest

from app.load_profile import load_duration_curve


class TestLoadDurationCurve:
    def test_sorted_descending(self) -> None:
        result = load_duration_curve([3.0, 1.0, 5.0, 2.0, 4.0])
        assert result == [5.0, 4.0, 3.0, 2.0, 1.0]

    def test_single_element(self) -> None:
        assert load_duration_curve([7.0]) == [7.0]

    def test_already_sorted(self) -> None:
        values = [10.0, 8.0, 6.0, 4.0, 2.0]
        assert load_duration_curve(values) == values

    def test_all_equal_values(self) -> None:
        result = load_duration_curve([3.0, 3.0, 3.0])
        assert result == [3.0, 3.0, 3.0]

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            load_duration_curve([])

    def test_does_not_mutate_input(self) -> None:
        original = [2.0, 5.0, 1.0]
        load_duration_curve(original)
        assert original == [2.0, 5.0, 1.0]

    def test_length_preserved(self) -> None:
        values = list(range(24))
        result = load_duration_curve(values)
        assert len(result) == 24

    @pytest.mark.parametrize(
        "values,expected_first,expected_last",
        [
            ([1.0, 2.0, 3.0], 3.0, 1.0),
            ([100.0, 50.0, 75.0], 100.0, 50.0),
        ],
    )
    def test_first_is_max_last_is_min(
        self,
        values: list[float],
        expected_first: float,
        expected_last: float,
    ) -> None:
        result = load_duration_curve(values)
        assert result[0] == pytest.approx(expected_first)
        assert result[-1] == pytest.approx(expected_last)
