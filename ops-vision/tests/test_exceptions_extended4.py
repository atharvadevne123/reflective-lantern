"""Extended tests for ops-vision app/exceptions.py (batch 4)."""

from __future__ import annotations

import pytest

from app.exceptions import (
    DriftMonitorError,
    FeatureEngineeringError,
    ModelNotLoadedError,
    OpsVisionError,
    RunbookIndexError,
)


class TestOpsVisionErrorExtended:
    def test_is_exception_subclass(self) -> None:
        assert issubclass(OpsVisionError, Exception)

    def test_message_preserved(self) -> None:
        err = OpsVisionError("test message")
        assert "test message" in str(err)

    def test_repr_contains_class_name(self) -> None:
        err = OpsVisionError("x")
        assert "OpsVisionError" in repr(err)

    def test_repr_contains_message(self) -> None:
        err = OpsVisionError("my message")
        assert "my message" in repr(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(OpsVisionError):
            raise OpsVisionError("boom")


class TestModelNotLoadedErrorExtended:
    def test_is_ops_vision_error(self) -> None:
        assert issubclass(ModelNotLoadedError, OpsVisionError)

    def test_no_args_constructor(self) -> None:
        err = ModelNotLoadedError()
        assert err is not None

    def test_message_mentions_load(self) -> None:
        err = ModelNotLoadedError()
        assert "load" in str(err).lower()

    def test_can_be_raised(self) -> None:
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()

    def test_caught_as_ops_vision_error(self) -> None:
        with pytest.raises(OpsVisionError):
            raise ModelNotLoadedError()


class TestFeatureEngineeringErrorExtended:
    def test_is_ops_vision_error(self) -> None:
        assert issubclass(FeatureEngineeringError, OpsVisionError)

    def test_default_detail(self) -> None:
        err = FeatureEngineeringError()
        assert len(str(err)) > 0

    def test_custom_detail_stored(self) -> None:
        err = FeatureEngineeringError("custom fail")
        assert err.detail == "custom fail"

    def test_custom_detail_in_message(self) -> None:
        err = FeatureEngineeringError("pipeline broke")
        assert "pipeline broke" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(FeatureEngineeringError):
            raise FeatureEngineeringError("test")


class TestDriftMonitorErrorExtended:
    def test_is_ops_vision_error(self) -> None:
        assert issubclass(DriftMonitorError, OpsVisionError)

    def test_reason_stored(self) -> None:
        err = DriftMonitorError("not enough samples")
        assert err.reason == "not enough samples"

    def test_reason_in_message(self) -> None:
        err = DriftMonitorError("window too small")
        assert "window too small" in str(err)

    def test_message_prefix(self) -> None:
        err = DriftMonitorError("x")
        assert "Drift monitor" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(DriftMonitorError):
            raise DriftMonitorError("fail")


class TestRunbookIndexErrorExtended:
    def test_is_ops_vision_error(self) -> None:
        assert issubclass(RunbookIndexError, OpsVisionError)

    def test_reason_stored(self) -> None:
        err = RunbookIndexError("index empty")
        assert err.reason == "index empty"

    def test_reason_in_message(self) -> None:
        err = RunbookIndexError("FAISS not built")
        assert "FAISS not built" in str(err)

    def test_message_prefix(self) -> None:
        err = RunbookIndexError("x")
        assert "Runbook index" in str(err)

    def test_can_be_raised_and_caught(self) -> None:
        with pytest.raises(RunbookIndexError):
            raise RunbookIndexError("fail")

    def test_caught_as_ops_vision_error(self) -> None:
        with pytest.raises(OpsVisionError):
            raise RunbookIndexError("fail")
