"""Extended tests for social-pulse app/exceptions.py."""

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
)


class TestSocialPulseErrorExtended:
    def test_message_stored(self) -> None:
        err = SocialPulseError("test message")
        assert err.message == "test message"

    def test_default_code_internal_error(self) -> None:
        err = SocialPulseError("msg")
        assert err.code == "INTERNAL_ERROR"

    def test_custom_code(self) -> None:
        err = SocialPulseError("msg", code="MY_CODE")
        assert err.code == "MY_CODE"

    def test_is_exception(self) -> None:
        err = SocialPulseError("msg")
        assert isinstance(err, Exception)

    def test_str_representation(self) -> None:
        err = SocialPulseError("hello world")
        assert "hello world" in str(err)


class TestModelNotLoadedErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = ModelNotLoadedError()
        assert isinstance(err, SocialPulseError)

    def test_code_is_model_not_loaded(self) -> None:
        err = ModelNotLoadedError()
        assert err.code == "MODEL_NOT_LOADED"

    def test_message_mentions_train(self) -> None:
        err = ModelNotLoadedError()
        assert "train" in err.message.lower() or "load" in err.message.lower()

    def test_raises_correctly(self) -> None:
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()


class TestFeatureExtractionErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = FeatureExtractionError("bad input")
        assert isinstance(err, SocialPulseError)

    def test_code_correct(self) -> None:
        err = FeatureExtractionError("detail")
        assert err.code == "FEATURE_EXTRACTION_ERROR"

    def test_detail_in_message(self) -> None:
        err = FeatureExtractionError("missing feature X")
        assert "missing feature X" in err.message

    def test_raises_correctly(self) -> None:
        with pytest.raises(FeatureExtractionError):
            raise FeatureExtractionError("fail")


class TestDatabaseErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = DatabaseError("connection refused")
        assert isinstance(err, SocialPulseError)

    def test_code_database_error(self) -> None:
        err = DatabaseError("fail")
        assert err.code == "DATABASE_ERROR"

    def test_detail_in_message(self) -> None:
        err = DatabaseError("timeout")
        assert "timeout" in err.message

    def test_raises_correctly(self) -> None:
        with pytest.raises(DatabaseError):
            raise DatabaseError("problem")


class TestDriftCheckErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = DriftCheckError("ks test failed")
        assert isinstance(err, SocialPulseError)

    def test_code_drift_check_error(self) -> None:
        err = DriftCheckError("failed")
        assert err.code == "DRIFT_CHECK_ERROR"

    def test_detail_in_message(self) -> None:
        err = DriftCheckError("insufficient data")
        assert "insufficient data" in err.message


class TestRateLimitExceededErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = RateLimitExceededError()
        assert isinstance(err, SocialPulseError)

    def test_code_rate_limited(self) -> None:
        err = RateLimitExceededError()
        assert err.code == "RATE_LIMITED"

    def test_client_ip_stored(self) -> None:
        err = RateLimitExceededError("1.2.3.4")
        assert err.client_ip == "1.2.3.4"

    def test_default_client_ip_unknown(self) -> None:
        err = RateLimitExceededError()
        assert err.client_ip == "unknown"

    def test_ip_in_message(self) -> None:
        err = RateLimitExceededError("10.0.0.1")
        assert "10.0.0.1" in err.message


class TestInvalidFeatureVectorErrorExtended:
    def test_is_social_pulse_error(self) -> None:
        err = InvalidFeatureVectorError(10, 5)
        assert isinstance(err, SocialPulseError)

    def test_code_invalid_feature_vector(self) -> None:
        err = InvalidFeatureVectorError(10, 5)
        assert err.code == "INVALID_FEATURE_VECTOR"

    def test_expected_stored(self) -> None:
        err = InvalidFeatureVectorError(10, 5)
        assert err.expected == 10

    def test_got_stored(self) -> None:
        err = InvalidFeatureVectorError(10, 5)
        assert err.got == 5

    def test_values_in_message(self) -> None:
        err = InvalidFeatureVectorError(10, 5)
        assert "10" in err.message
        assert "5" in err.message
