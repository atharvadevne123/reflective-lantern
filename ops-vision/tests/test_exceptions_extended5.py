"""Fifth extended batch of tests for ops-vision custom exceptions."""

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
    def test_is_exception(self):
        err = OpsVisionError("test")
        assert isinstance(err, Exception)

    def test_message_preserved(self):
        err = OpsVisionError("my message")
        assert str(err) == "my message"

    def test_repr_includes_class_name(self):
        err = OpsVisionError("test")
        assert "OpsVisionError" in repr(err)

    def test_repr_includes_message(self):
        err = OpsVisionError("test msg")
        assert "test msg" in repr(err)

    def test_subclass_repr(self):
        err = ModelNotLoadedError()
        assert "ModelNotLoadedError" in repr(err)


class TestModelNotLoadedErrorExtended:
    def test_is_ops_vision_error(self):
        err = ModelNotLoadedError()
        assert isinstance(err, OpsVisionError)

    def test_message_mentions_load(self):
        err = ModelNotLoadedError()
        assert "load" in str(err).lower()

    def test_no_args_required(self):
        err = ModelNotLoadedError()
        assert err is not None

    def test_can_be_raised(self):
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()


class TestFeatureEngineeringErrorExtended:
    def test_default_message(self):
        err = FeatureEngineeringError()
        assert "Feature engineering" in str(err)

    def test_custom_detail(self):
        err = FeatureEngineeringError("missing column X")
        assert "missing column X" in str(err)

    def test_detail_attribute(self):
        err = FeatureEngineeringError("test detail")
        assert err.detail == "test detail"

    def test_is_ops_vision_error(self):
        assert isinstance(FeatureEngineeringError(), OpsVisionError)

    def test_can_be_raised_and_caught(self):
        with pytest.raises(FeatureEngineeringError) as exc_info:
            raise FeatureEngineeringError("bad transform")
        assert "bad transform" in str(exc_info.value)

    @pytest.mark.parametrize("detail", ["missing col", "NaN values", "shape mismatch"])
    def test_various_details(self, detail):
        err = FeatureEngineeringError(detail)
        assert detail in str(err)


class TestDriftMonitorErrorExtended:
    def test_reason_in_message(self):
        err = DriftMonitorError("not enough samples")
        assert "not enough samples" in str(err)

    def test_reason_attribute(self):
        err = DriftMonitorError("low count")
        assert err.reason == "low count"

    def test_is_ops_vision_error(self):
        assert isinstance(DriftMonitorError("x"), OpsVisionError)

    def test_message_format(self):
        err = DriftMonitorError("my reason")
        assert "Drift monitor error" in str(err)

    def test_can_be_caught_as_base(self):
        with pytest.raises(OpsVisionError):
            raise DriftMonitorError("fail")


class TestRunbookIndexErrorExtended:
    def test_reason_in_message(self):
        err = RunbookIndexError("index not built")
        assert "index not built" in str(err)

    def test_reason_attribute(self):
        err = RunbookIndexError("rebuild failed")
        assert err.reason == "rebuild failed"

    def test_is_ops_vision_error(self):
        assert isinstance(RunbookIndexError("x"), OpsVisionError)

    def test_message_format(self):
        err = RunbookIndexError("my reason")
        assert "Runbook index error" in str(err)

    @pytest.mark.parametrize("reason", ["FAISS unavailable", "empty vectors", "dim mismatch"])
    def test_various_reasons(self, reason):
        err = RunbookIndexError(reason)
        assert reason in str(err)
