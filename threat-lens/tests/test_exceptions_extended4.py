"""Further extended exception tests for Threat-Lens."""

from __future__ import annotations

import pytest

from app.exceptions import (
    BatchTooLargeError,
    FeatureMismatchError,
    ModelNotLoadedError,
    RetrieverNotReadyError,
    ThreatLensError,
)


def test_threat_lens_error_is_exception():
    exc = ThreatLensError("base error")
    assert isinstance(exc, Exception)


def test_model_not_loaded_default_message():
    exc = ModelNotLoadedError()
    assert "not loaded" in str(exc).lower()


def test_model_not_loaded_custom_message():
    exc = ModelNotLoadedError("Custom model error")
    assert str(exc) == "Custom model error"


def test_model_not_loaded_is_threat_lens_error():
    exc = ModelNotLoadedError()
    assert isinstance(exc, ThreatLensError)


def test_feature_mismatch_stores_expected():
    exc = FeatureMismatchError(expected=10, received=8)
    assert exc.expected == 10


def test_feature_mismatch_stores_received():
    exc = FeatureMismatchError(expected=10, received=8)
    assert exc.received == 8


def test_feature_mismatch_message_mentions_counts():
    exc = FeatureMismatchError(expected=15, received=12)
    assert "15" in str(exc)
    assert "12" in str(exc)


def test_feature_mismatch_is_threat_lens_error():
    exc = FeatureMismatchError(expected=10, received=8)
    assert isinstance(exc, ThreatLensError)


def test_retriever_not_ready_default_message():
    exc = RetrieverNotReadyError()
    assert (
        "not built" in str(exc).lower()
        or "not ready" in str(exc).lower()
        or "index" in str(exc).lower()
    )


def test_retriever_not_ready_custom_message():
    exc = RetrieverNotReadyError("Index not initialized")
    assert str(exc) == "Index not initialized"


def test_retriever_not_ready_is_threat_lens_error():
    exc = RetrieverNotReadyError()
    assert isinstance(exc, ThreatLensError)


def test_batch_too_large_stores_size():
    exc = BatchTooLargeError(size=1000, maximum=100)
    assert exc.size == 1000


def test_batch_too_large_stores_maximum():
    exc = BatchTooLargeError(size=1000, maximum=100)
    assert exc.maximum == 100


def test_batch_too_large_message_mentions_numbers():
    exc = BatchTooLargeError(size=500, maximum=50)
    assert "500" in str(exc)
    assert "50" in str(exc)


def test_batch_too_large_is_threat_lens_error():
    exc = BatchTooLargeError(size=100, maximum=10)
    assert isinstance(exc, ThreatLensError)


@pytest.mark.parametrize(
    "expected,received",
    [(10, 5), (20, 15), (100, 99), (1, 0)],
)
def test_feature_mismatch_various_counts(expected, received):
    exc = FeatureMismatchError(expected=expected, received=received)
    assert exc.expected == expected
    assert exc.received == received


@pytest.mark.parametrize(
    "size,maximum",
    [(100, 10), (1000, 500), (5, 4)],
)
def test_batch_too_large_various_sizes(size, maximum):
    exc = BatchTooLargeError(size=size, maximum=maximum)
    assert exc.size == size
    assert exc.maximum == maximum
