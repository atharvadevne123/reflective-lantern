"""Extended tests for app/collection_utils.py – sliding_window, group_by, zip_with_index."""

from __future__ import annotations

import pytest

from app.collection_utils import (
    deep_merge,
    flatten,
    group_by,
    sliding_window,
    unique_ordered,
    zip_with_index,
)


class TestSlidingWindow:
    def test_basic_window(self) -> None:
        result = sliding_window([1, 2, 3, 4], size=2, step=1)
        assert result == [[1, 2], [2, 3], [3, 4]]

    def test_step_2(self) -> None:
        result = sliding_window([1, 2, 3, 4, 5], size=2, step=2)
        assert result == [[1, 2], [3, 4]]

    def test_window_equals_length(self) -> None:
        result = sliding_window([1, 2, 3], size=3)
        assert result == [[1, 2, 3]]

    def test_empty_list(self) -> None:
        assert sliding_window([], size=2) == []

    def test_window_larger_than_list(self) -> None:
        result = sliding_window([1, 2], size=5)
        assert result == []

    @pytest.mark.parametrize(
        "items,size,step,expected",
        [
            ([1, 2, 3], 1, 1, [[1], [2], [3]]),
            ([1, 2, 3, 4], 3, 1, [[1, 2, 3], [2, 3, 4]]),
        ],
    )
    def test_parametrized(self, items, size, step, expected) -> None:
        assert sliding_window(items, size=size, step=step) == expected


class TestGroupBy:
    def test_group_by_even_odd(self) -> None:
        result = group_by([1, 2, 3, 4], key=lambda x: x % 2 == 0)
        assert set(result[True]) == {2, 4}
        assert set(result[False]) == {1, 3}

    def test_group_by_first_char(self) -> None:
        result = group_by(["apple", "apricot", "banana"], key=lambda s: s[0])
        assert result["a"] == ["apple", "apricot"]
        assert result["b"] == ["banana"]

    def test_empty_list(self) -> None:
        assert group_by([], key=str) == {}

    def test_all_same_group(self) -> None:
        result = group_by([1, 2, 3], key=lambda _: "all")
        assert result["all"] == [1, 2, 3]


class TestZipWithIndex:
    def test_basic(self) -> None:
        result = zip_with_index(["a", "b", "c"])
        assert result == [(0, "a"), (1, "b"), (2, "c")]

    def test_start_at_one(self) -> None:
        result = zip_with_index(["x", "y"], start=1)
        assert result == [(1, "x"), (2, "y")]

    def test_empty(self) -> None:
        assert zip_with_index([]) == []


class TestDeepMerge:
    def test_non_overlapping_keys(self) -> None:
        result = deep_merge({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_override_wins(self) -> None:
        result = deep_merge({"a": 1}, {"a": 2})
        assert result["a"] == 2

    def test_nested_merge(self) -> None:
        result = deep_merge({"x": {"a": 1, "b": 2}}, {"x": {"b": 99, "c": 3}})
        assert result["x"]["a"] == 1
        assert result["x"]["b"] == 99
        assert result["x"]["c"] == 3

    def test_base_not_mutated(self) -> None:
        base = {"a": 1}
        deep_merge(base, {"b": 2})
        assert "b" not in base


class TestUniqueOrdered:
    def test_no_duplicates(self) -> None:
        assert unique_ordered([1, 2, 3]) == [1, 2, 3]

    def test_preserves_first_occurrence_order(self) -> None:
        assert unique_ordered([3, 1, 2, 1, 3]) == [3, 1, 2]

    def test_empty(self) -> None:
        assert unique_ordered([]) == []


class TestFlatten:
    def test_nested_list(self) -> None:
        assert flatten([[1, 2], [3, 4]]) == [1, 2, 3, 4]

    def test_already_flat(self) -> None:
        assert flatten([1, 2, 3]) == [1, 2, 3]

    def test_empty(self) -> None:
        assert flatten([]) == []

    def test_deeply_nested(self) -> None:
        result = flatten([[1, [2, 3]], [4]])
        assert 1 in result and 4 in result
