"""Extended tests for collection_utils module."""
import pytest
from app.collection_utils import (
    chunk,
    flatten,
    frequency_map,
    group_by,
    unique_ordered,
    sliding_window,
    partition,
    first_or_default,
)


class TestChunk:
    def test_even_split(self):
        assert chunk([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

    def test_remainder(self):
        result = chunk([1, 2, 3, 4, 5], 2)
        assert result[-1] == [5]

    def test_empty_list(self):
        assert chunk([], 2) == []

    def test_chunk_larger_than_list(self):
        assert chunk([1, 2], 10) == [[1, 2]]


class TestFlatten:
    def test_basic(self):
        assert flatten([[1, 2], [3, 4]]) == [1, 2, 3, 4]

    def test_empty_sublists(self):
        assert flatten([[], [1], []]) == [1]

    def test_already_flat(self):
        assert flatten([[1, 2, 3]]) == [1, 2, 3]


class TestFrequencyMap:
    def test_basic_counts(self):
        result = frequency_map([1, 2, 2, 3, 3, 3])
        assert result[3] == 3
        assert result[2] == 2
        assert result[1] == 1

    def test_empty(self):
        assert frequency_map([]) == {}

    def test_single_element(self):
        assert frequency_map([5]) == {5: 1}


class TestGroupBy:
    def test_odd_even(self):
        result = group_by([1, 2, 3, 4], lambda x: x % 2)
        assert sorted(result[0]) == [2, 4]
        assert sorted(result[1]) == [1, 3]

    def test_all_same_key(self):
        result = group_by([1, 2, 3], lambda x: "a")
        assert result["a"] == [1, 2, 3]


class TestUniqueOrdered:
    def test_preserves_order(self):
        assert unique_ordered([3, 1, 2, 1, 3]) == [3, 1, 2]

    def test_all_unique(self):
        assert unique_ordered([1, 2, 3]) == [1, 2, 3]

    def test_empty(self):
        assert unique_ordered([]) == []


class TestSlidingWindow:
    def test_window_of_3(self):
        result = sliding_window([1, 2, 3, 4, 5], 3)
        assert result == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]

    def test_window_equals_length(self):
        result = sliding_window([1, 2, 3], 3)
        assert result == [[1, 2, 3]]

    def test_window_of_1(self):
        result = sliding_window([1, 2, 3], 1)
        assert len(result) == 3


class TestPartition:
    def test_even_odd(self):
        evens, odds = partition([1, 2, 3, 4, 5, 6], lambda x: x % 2 == 0)
        assert sorted(evens) == [2, 4, 6]
        assert sorted(odds) == [1, 3, 5]

    def test_all_match(self):
        matched, rest = partition([2, 4, 6], lambda x: x % 2 == 0)
        assert len(rest) == 0


class TestFirstOrDefault:
    def test_returns_first(self):
        assert first_or_default([1, 2, 3], default=0) == 1

    def test_empty_returns_default(self):
        assert first_or_default([], default=99) == 99

    def test_none_default(self):
        assert first_or_default([], default=None) is None
