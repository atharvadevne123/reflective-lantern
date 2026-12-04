"""Third extended batch of tests for threat-lens custom exceptions."""

from __future__ import annotations

import pytest

from app.exceptions import (
    BatchTooLargeError,
    FeatureMismatchError,
    ModelNotLoadedError,
    RetrieverNotReadyError,
    ThreatLensError,
)


class TestThreatLensError:
    def test_is_exception(self):
        err = ThreatLensError("test")
        assert isinstance(err, Exception)

    def test_message_preserved(self):
        err = ThreatLensError("my message")
        assert str(err) == "my message"

    def test_subclasses_are_threat_lens_errors(self):
        assert isinstance(ModelNotLoadedError(), ThreatLensError)
        assert isinstance(RetrieverNotReadyError(), ThreatLensError)
        assert isinstance(FeatureMismatchError(5, 3), ThreatLensError)
        assert isinstance(BatchTooLargeError(10, 5), ThreatLensError)


class TestModelNotLoadedError:
    def test_default_message(self):
        err = ModelNotLoadedError()
        assert "not loaded" in str(err).lower()

    def test_custom_message(self):
        err = ModelNotLoadedError("custom msg")
        assert "custom msg" in str(err)

    def test_can_be_raised(self):
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()

    def test_caught_as_base(self):
        with pytest.raises(ThreatLensError):
            raise ModelNotLoadedError()


class TestFeatureMismatchError:
    def test_expected_in_message(self):
        err = FeatureMismatchError(10, 5)
        assert "10" in str(err)

    def test_received_in_message(self):
        err = FeatureMismatchError(10, 5)
        assert "5" in str(err)

    def test_expected_attribute(self):
        err = FeatureMismatchError(10, 5)
        assert err.expected == 10

    def test_received_attribute(self):
        err = FeatureMismatchError(10, 5)
        assert err.received == 5

    def test_can_be_raised_and_caught(self):
        with pytest.raises(FeatureMismatchError) as exc_info:
            raise FeatureMismatchError(10, 5)
        assert exc_info.value.expected == 10

    @pytest.mark.parametrize("expected,received", [(5, 3), (100, 50), (1, 10)])
    def test_various_mismatches(self, expected, received):
        err = FeatureMismatchError(expected, received)
        assert str(expected) in str(err)
        assert str(received) in str(err)


class TestRetrieverNotReadyError:
    def test_default_message(self):
        err = RetrieverNotReadyError()
        assert "not built" in str(err).lower() or "index" in str(err).lower()

    def test_custom_message(self):
        err = RetrieverNotReadyError("custom error")
        assert "custom error" in str(err)

    def test_can_be_raised(self):
        with pytest.raises(RetrieverNotReadyError):
            raise RetrieverNotReadyError()

    def test_caught_as_base(self):
        with pytest.raises(ThreatLensError):
            raise RetrieverNotReadyError()


class TestBatchTooLargeError:
    def test_size_in_message(self):
        err = BatchTooLargeError(10, 5)
        assert "10" in str(err)

    def test_maximum_in_message(self):
        err = BatchTooLargeError(10, 5)
        assert "5" in str(err)

    def test_size_attribute(self):
        err = BatchTooLargeError(10, 5)
        assert err.size == 10

    def test_maximum_attribute(self):
        err = BatchTooLargeError(10, 5)
        assert err.maximum == 5

    def test_can_be_raised(self):
        with pytest.raises(BatchTooLargeError):
            raise BatchTooLargeError(100, 10)

    def test_caught_as_base(self):
        with pytest.raises(ThreatLensError):
            raise BatchTooLargeError(100, 10)

    @pytest.mark.parametrize("size,max_", [(6, 5), (1000, 100), (2, 1)])
    def test_various_sizes(self, size, max_):
        err = BatchTooLargeError(size, max_)
        assert err.size == size
        assert err.maximum == max_
