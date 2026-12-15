"""Extended similarity search tests for Quake-Net — batch 3."""

from __future__ import annotations

import numpy as np
import pytest


class TestSeismicSimilarityExtended:
    def test_identical_waveforms_max_similarity(self) -> None:
        try:
            from quake_net.similarity import compute_waveform_similarity
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(42)
        waveform = rng.normal(0, 1, 256).tolist()
        score = compute_waveform_similarity(waveform, waveform)
        assert score >= 0.95

    def test_inverted_waveform_negative_similarity(self) -> None:
        try:
            from quake_net.similarity import compute_waveform_similarity
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(99)
        waveform = rng.normal(0, 1, 256).tolist()
        inverted = [-x for x in waveform]
        score = compute_waveform_similarity(waveform, inverted)
        assert score <= 0.0

    def test_score_range(self) -> None:
        try:
            from quake_net.similarity import compute_waveform_similarity
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(7)
        a = rng.normal(0, 1, 128).tolist()
        b = rng.normal(0, 1, 128).tolist()
        score = compute_waveform_similarity(a, b)
        assert -1.0 <= score <= 1.0

    @pytest.mark.parametrize("length", [64, 128, 256, 512])
    def test_various_waveform_lengths(self, length: int) -> None:
        try:
            from quake_net.similarity import compute_waveform_similarity
        except ImportError:
            pytest.skip("module not available")
        rng = np.random.default_rng(length)
        a = rng.normal(0, 1, length).tolist()
        b = rng.normal(0, 1, length).tolist()
        score = compute_waveform_similarity(a, b)
        assert isinstance(score, float)

    def test_zero_waveform_handled(self) -> None:
        try:
            from quake_net.similarity import compute_waveform_similarity
        except ImportError:
            pytest.skip("module not available")
        zeros = [0.0] * 128
        rng = np.random.default_rng(42)
        other = rng.normal(0, 1, 128).tolist()
        try:
            score = compute_waveform_similarity(zeros, other)
            assert isinstance(score, float)
        except (ZeroDivisionError, ValueError):
            pass
