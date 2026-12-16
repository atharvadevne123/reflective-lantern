"""Extended tests for similarity module."""
import pytest

from app.similarity import (
    cosine_distance,
    dice_similarity,
    euclidean_distance,
    hamming_distance,
    jaccard_similarity,
    manhattan_distance,
    pearson_correlation,
)


class TestCosineDistance:
    def test_identical_vectors(self):
        assert cosine_distance([1, 1], [1, 1]) == pytest.approx(0.0, abs=1e-9)

    def test_orthogonal_vectors(self):
        assert cosine_distance([1, 0], [0, 1]) == pytest.approx(1.0)

    def test_opposite_direction(self):
        result = cosine_distance([1, 0], [-1, 0])
        assert result == pytest.approx(2.0, abs=1e-9)


class TestEuclideanDistance:
    def test_3_4_5_triangle(self):
        assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0)

    def test_same_point(self):
        assert euclidean_distance([1, 2], [1, 2]) == pytest.approx(0.0)

    def test_1d(self):
        assert euclidean_distance([0], [5]) == pytest.approx(5.0)


class TestJaccardSimilarity:
    def test_identical_sets(self):
        assert jaccard_similarity({1, 2, 3}, {1, 2, 3}) == pytest.approx(1.0)

    def test_disjoint_sets(self):
        assert jaccard_similarity({1, 2}, {3, 4}) == pytest.approx(0.0)

    def test_partial_overlap(self):
        result = jaccard_similarity({1, 2, 3}, {2, 3, 4})
        assert result == pytest.approx(0.5, rel=1e-3)


class TestManhattanDistance:
    def test_basic(self):
        assert manhattan_distance([0, 0], [3, 4]) == pytest.approx(7.0)

    def test_same_point(self):
        assert manhattan_distance([5, 5], [5, 5]) == pytest.approx(0.0)

    def test_1d(self):
        assert manhattan_distance([0], [10]) == pytest.approx(10.0)


class TestPearsonCorrelation:
    def test_perfect_positive(self):
        assert pearson_correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]) == pytest.approx(1.0)

    def test_perfect_negative(self):
        result = pearson_correlation([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
        assert result == pytest.approx(-1.0)

    def test_uncorrelated(self):
        result = pearson_correlation([1, 2, 3, 4, 5], [3, 3, 3, 3, 3])
        assert abs(result) < 1e-9


class TestDiceSimilarity:
    def test_identical_sets(self):
        assert dice_similarity({1, 2, 3}, {1, 2, 3}) == pytest.approx(1.0)

    def test_disjoint_sets(self):
        assert dice_similarity({1, 2}, {3, 4}) == pytest.approx(0.0)

    def test_partial_overlap(self):
        result = dice_similarity({1, 2, 3}, {2, 3, 4})
        assert result == pytest.approx(2 / 3, rel=1e-3)


class TestHammingDistance:
    def test_identical_strings(self):
        assert hamming_distance("abc", "abc") == 0

    def test_one_difference(self):
        assert hamming_distance("abc", "axc") == 1

    def test_all_different(self):
        assert hamming_distance("abc", "xyz") == 3
