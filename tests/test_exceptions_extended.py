"""Extended tests for app.exceptions – exception hierarchy and attributes."""

from __future__ import annotations

import pytest

from app.exceptions import (
    ConfigurationError,
    DatabaseError,
    DriftDetectionError,
    ExternalServiceError,
    FeatureExtractionError,
    FeatureValidationError,
    LogisticsFlowError,
    ModelNotLoadedError,
    PredictionError,
    RateLimitExceededError,
)


class TestBaseException:
    def test_base_is_exception(self) -> None:
        err = LogisticsFlowError()
        assert isinstance(err, Exception)

    def test_custom_detail(self) -> None:
        err = LogisticsFlowError("custom detail")
        assert "custom detail" in str(err)

    def test_default_detail_non_empty(self) -> None:
        err = LogisticsFlowError()
        assert len(err.detail) > 0

    def test_has_status_code(self) -> None:
        err = LogisticsFlowError()
        assert isinstance(err.status_code, int)
        assert err.status_code >= 400


class TestSubclassHierarchy:
    @pytest.mark.parametrize(
        "exc_class",
        [
            ModelNotLoadedError,
            FeatureExtractionError,
            RateLimitExceededError,
            PredictionError,
            FeatureValidationError,
            DatabaseError,
            DriftDetectionError,
            ConfigurationError,
            ExternalServiceError,
        ],
    )
    def test_is_subclass_of_base(self, exc_class: type) -> None:
        assert issubclass(exc_class, LogisticsFlowError)

    def test_model_not_loaded_raises(self) -> None:
        with pytest.raises(ModelNotLoadedError):
            raise ModelNotLoadedError()

    def test_rate_limit_status_code(self) -> None:
        err = RateLimitExceededError()
        assert err.status_code == 429

    def test_database_error_status_code(self) -> None:
        err = DatabaseError()
        assert err.status_code >= 500

    def test_external_service_error_status_code(self) -> None:
        err = ExternalServiceError()
        assert err.status_code >= 400


class TestExceptionMessages:
    def test_model_not_loaded_has_detail(self) -> None:
        err = ModelNotLoadedError("model v2 not loaded")
        assert "model v2 not loaded" in err.detail

    def test_feature_validation_error_detail(self) -> None:
        err = FeatureValidationError("temperature out of range")
        assert "temperature" in err.detail

    def test_configuration_error_catchable_as_base(self) -> None:
        with pytest.raises(LogisticsFlowError):
            raise ConfigurationError("missing API key")
