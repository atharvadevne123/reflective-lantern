"""Extended tests for Cyber-Guard MLflow tracking utilities."""

from __future__ import annotations

import pytest

from app.tracking import (
    is_tracking_enabled,
    log_metrics,
    log_params,
    track_run,
)


class TestIsTrackingEnabled:
    def test_disabled_without_uri(self):
        import app.tracking as t

        original = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            assert t.is_tracking_enabled() is False
        finally:
            t.MLFLOW_TRACKING_URI = original

    def test_returns_bool(self):
        result = is_tracking_enabled()
        assert isinstance(result, bool)


class TestTrackRun:
    def test_no_op_when_tracking_disabled(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            executed = []
            with track_run("test-run"):
                executed.append(True)
            assert executed == [True]
        finally:
            t.MLFLOW_TRACKING_URI = original_uri

    def test_context_manager_completes(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            with track_run("test-run"):
                pass
        finally:
            t.MLFLOW_TRACKING_URI = original_uri

    def test_exception_propagates(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            with pytest.raises(ValueError):
                with track_run("test"):
                    raise ValueError("test error")
        finally:
            t.MLFLOW_TRACKING_URI = original_uri


class TestLogMetrics:
    def test_no_op_when_disabled(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            log_metrics({"accuracy": 0.95, "loss": 0.05})
        finally:
            t.MLFLOW_TRACKING_URI = original_uri

    def test_accepts_int_values(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            log_metrics({"count": 100})
        finally:
            t.MLFLOW_TRACKING_URI = original_uri

    def test_ignores_non_numeric_values(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            log_metrics({"name": "test", "score": 0.9})
        finally:
            t.MLFLOW_TRACKING_URI = original_uri


class TestLogParams:
    def test_no_op_when_disabled(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            log_params({"model": "xgboost", "n_estimators": "100"})
        finally:
            t.MLFLOW_TRACKING_URI = original_uri

    def test_empty_dict_no_error(self):
        import app.tracking as t

        original_uri = t.MLFLOW_TRACKING_URI
        t.MLFLOW_TRACKING_URI = ""
        try:
            log_params({})
        finally:
            t.MLFLOW_TRACKING_URI = original_uri
