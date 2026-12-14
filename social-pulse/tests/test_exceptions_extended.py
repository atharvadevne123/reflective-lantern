"""Extended tests for custom exception classes and helpers."""

from __future__ import annotations

import pytest

from app.exceptions import (
    DatabaseError,
    DriftCheckError,
    FeatureExtractionError,
    InvalidFeatureVectorError,
    ModelNotLoadedError,
    RateLimitExceededError,
    SocialPulseError,
    error_code,
    is_social_pulse_error,
)


def test_social_pulse_error_message() -> None:
    exc = SocialPulseError("something went wrong")
    assert str(exc) == "something went wrong"
    assert exc.code == "INTERNAL_ERROR"


def test_social_pulse_error_custom_code() -> None:
    exc = SocialPulseError("oops", code="MY_CODE")
    assert exc.code == "MY_CODE"


def test_model_not_loaded_error() -> None:
    exc = ModelNotLoadedError()
    assert exc.code == "MODEL_NOT_LOADED"
    assert "not loaded" in str(exc).lower()


def test_feature_extraction_error() -> None:
    exc = FeatureExtractionError("bad input")
    assert exc.code == "FEATURE_EXTRACTION_ERROR"
    assert "bad input" in str(exc)


def test_database_error() -> None:
    exc = DatabaseError("connection refused")
    assert exc.code == "DATABASE_ERROR"
    assert "connection refused" in str(exc)


def test_drift_check_error() -> None:
    exc = DriftCheckError("nan value")
    assert exc.code == "DRIFT_CHECK_ERROR"
    assert "nan value" in str(exc)


def test_rate_limit_exceeded_error_default_ip() -> None:
    exc = RateLimitExceededError()
    assert exc.code == "RATE_LIMITED"
    assert exc.client_ip == "unknown"


def test_rate_limit_exceeded_error_custom_ip() -> None:
    exc = RateLimitExceededError("1.2.3.4")
    assert "1.2.3.4" in str(exc)
    assert exc.client_ip == "1.2.3.4"


def test_invalid_feature_vector_error() -> None:
    exc = InvalidFeatureVectorError(expected=128, got=64)
    assert exc.code == "INVALID_FEATURE_VECTOR"
    assert exc.expected == 128
    assert exc.got == 64


def test_is_social_pulse_error_true() -> None:
    assert is_social_pulse_error(SocialPulseError("x")) is True


def test_is_social_pulse_error_false() -> None:
    assert is_social_pulse_error(ValueError("x")) is False


def test_error_code_social_pulse() -> None:
    exc = SocialPulseError("test", code="TEST_CODE")
    assert error_code(exc) == "TEST_CODE"


def test_error_code_generic_exception() -> None:
    assert error_code(RuntimeError("boom")) == "UNKNOWN"


def test_all_subclasses_inherit_base() -> None:
    for cls in [
        ModelNotLoadedError,
        FeatureExtractionError,
        DatabaseError,
        DriftCheckError,
        RateLimitExceededError,
    ]:
        assert issubclass(cls, SocialPulseError)
