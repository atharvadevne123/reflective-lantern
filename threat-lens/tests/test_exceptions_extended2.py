"""Extended tests for threat-lens app/exceptions.py (batch 2)."""

from __future__ import annotations

import pytest

from app.exceptions import (
    BatchTooLargeError,
    FeatureMismatchError,
    ModelNotLoadedError,
    RetrieverNotReadyError,
    ThreatLensError,
)


class TestThreatLensErrorExtended:
    def test_is_exception_subclass(self) -> None:
        assert issubclass(ThreatLensError, Exception)

    def test_message_preserved(self) -> None:
        err = ThreatLensError("bad")
        assert "bad" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(ThreatLensError):
            raise ThreatLensError("test")


class TestModelNotLoadedErrorExtended:
    def test_is_threat_lens_error(self) -> None:
        assert issubclass(ModelNotLoadedError, ThreatLensError)

    def test_default_message_has_content(self) -> None:
        err = ModelNotLoadedError()
        assert len(str(err)) > 0

    def test_custom_message_stored(self) -> None:
        err = ModelNotLoadedError("custom message")
        assert "custom message" in str(err)

    def test_can_be_raised(self) -> None:
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()

    def test_caught_as_base(self) -> None:
        with pytest.raises(ThreatLensError):
            raise ModelNotLoadedError()


class TestFeatureMismatchErrorExtended:
    def test_is_threat_lens_error(self) -> None:
        assert issubclass(FeatureMismatchError, ThreatLensError)

    def test_expected_stored(self) -> None:
        err = FeatureMismatchError(10, 8)
        assert err.expected == 10

    def test_received_stored(self) -> None:
        err = FeatureMismatchError(10, 8)
        assert err.received == 8

    def test_message_mentions_expected(self) -> None:
        err = FeatureMismatchError(15, 10)
        assert "15" in str(err)

    def test_message_mentions_received(self) -> None:
        err = FeatureMismatchError(15, 10)
        assert "10" in str(err)

    def test_can_be_raised(self) -> None:
        with pytest.raises(FeatureMismatchError):
            raise FeatureMismatchError(5, 3)


class TestRetrieverNotReadyErrorExtended:
    def test_is_threat_lens_error(self) -> None:
        assert issubclass(RetrieverNotReadyError, ThreatLensError)

    def test_default_message(self) -> None:
        err = RetrieverNotReadyError()
        assert len(str(err)) > 0

    def test_custom_message(self) -> None:
        err = RetrieverNotReadyError("index missing")
        assert "index missing" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(RetrieverNotReadyError):
            raise RetrieverNotReadyError()


class TestBatchTooLargeErrorExtended:
    def test_is_threat_lens_error(self) -> None:
        assert issubclass(BatchTooLargeError, ThreatLensError)

    def test_size_stored(self) -> None:
        err = BatchTooLargeError(200, 100)
        assert err.size == 200

    def test_maximum_stored(self) -> None:
        err = BatchTooLargeError(200, 100)
        assert err.maximum == 100

    def test_message_mentions_size(self) -> None:
        err = BatchTooLargeError(200, 100)
        assert "200" in str(err)

    def test_message_mentions_maximum(self) -> None:
        err = BatchTooLargeError(200, 100)
        assert "100" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(BatchTooLargeError):
            raise BatchTooLargeError(300, 100)

    def test_caught_as_base(self) -> None:
        with pytest.raises(ThreatLensError):
            raise BatchTooLargeError(300, 100)
