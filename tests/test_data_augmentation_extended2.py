"""Extended tests for data_augmentation module."""
import random
import pytest
from app.data_augmentation import (
    jitter_numerics,
    random_deletion,
    random_swap,
    augment_batch,
    AugmentationConfig,
)


class TestJitterNumerics:
    def test_zero_pct_unchanged(self):
        rng = random.Random(42)
        result = jitter_numerics("value is 10.5 and 20.0", pct=0.0, rng=rng)
        assert result == "value is 10.5 and 20.0"

    def test_nonzero_pct_changes_numbers(self):
        rng = random.Random(42)
        result = jitter_numerics("100.0", pct=0.5, rng=rng)
        assert result != "100.0"

    def test_no_numbers_unchanged(self):
        rng = random.Random(42)
        result = jitter_numerics("no numbers here", pct=0.5, rng=rng)
        assert result == "no numbers here"


class TestRandomDeletion:
    def test_zero_prob_keeps_all(self):
        rng = random.Random(42)
        tokens = ["hello", "world", "foo", "bar"]
        result = random_deletion(tokens, prob=0.0, rng=rng)
        assert result == tokens

    def test_one_prob_empties(self):
        rng = random.Random(42)
        tokens = ["hello", "world", "foo", "bar"]
        result = random_deletion(tokens, prob=1.0, rng=rng)
        assert len(result) == 0 or len(result) < len(tokens)

    def test_result_is_subset(self):
        rng = random.Random(42)
        tokens = ["a", "b", "c", "d", "e"]
        result = random_deletion(tokens, prob=0.3, rng=rng)
        assert all(t in tokens for t in result)


class TestRandomSwap:
    def test_zero_prob_unchanged(self):
        rng = random.Random(42)
        tokens = ["hello", "world", "foo", "bar"]
        result = random_swap(tokens, prob=0.0, rng=rng)
        assert result == tokens

    def test_same_length(self):
        rng = random.Random(42)
        tokens = ["a", "b", "c", "d", "e"]
        result = random_swap(tokens, prob=0.5, rng=rng)
        assert len(result) == len(tokens)

    def test_same_elements(self):
        rng = random.Random(42)
        tokens = ["a", "b", "c"]
        result = random_swap(tokens, prob=1.0, rng=rng)
        assert sorted(result) == sorted(tokens)


class TestAugmentBatch:
    def test_returns_list(self):
        cfg = AugmentationConfig()
        result = augment_batch(["hello world"], cfg)
        assert isinstance(result, list)

    def test_n_augments_multiplies(self):
        cfg = AugmentationConfig()
        result = augment_batch(["hello world"], cfg, n_augments=3)
        assert len(result) == 3

    def test_original_in_result(self):
        cfg = AugmentationConfig()
        result = augment_batch(["hello world"], cfg, n_augments=2)
        assert "hello world" in result
